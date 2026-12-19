"""Dual hotspot pilot. Train on counterfactual branches, test with observations only."""
from pathlib import Path
import sys, copy, time, json, hashlib, subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.screen_dynamic_sfc import (ROOT, DynamicSFC, HotspotFollower, load_protocol,
    geometry_from_config, predicted_observation, ledger_hash, action, atomic_json)
from algos.v2_bundle import bundle

torch.set_num_threads(1)
CFG = ROOT/'conf/scenarios/dual_hotspot_symmetric_v1.json'
OUT = ROOT/'experiments/research_20261218/dual_chunk_v1'
P, C = load_protocol(CFG)
G = geometry_from_config(C)
H, K = 6, 8


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def context(obs, motion):
    state = predicted_observation(obs, motion, G)['state']
    pos = state[:50].reshape(5,10)[:,:2]
    tasks = state[77:102].reshape(5,5)
    cost = obs['placement_context'].reshape(5,5,6)[:,:,0]*1.5
    return np.concatenate([pos.ravel(), tasks.ravel(), cost.ravel(), obs['backlog_s']]).astype('f')


def collect(seed):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    env = DynamicSFC(C)
    obs, _ = env.reset(seed=seed)
    follower = HotspotFollower(G)
    data = []
    try:
        for t in range(75):
            before = copy.deepcopy(follower)
            motion = follower(obs)
            routes = bundle(obs, G, motion)[0]
            if t % 6 == seed % 6 and t <= 74:
                plans, scores = [], []
                seqs = np.vstack([np.arange(10)[:,None]*np.ones((1,H),int),
                                  rng.integers(10,size=(14,H))])
                for seq in seqs:
                    b = copy.deepcopy(env, {id(env.episode_arrivals):[], id(env.config):env.config,
                        id(env.observation_space):env.observation_space, id(env.action_space):env.action_space})
                    f = copy.deepcopy(before)
                    o = obs
                    plan, reward = [], 0.
                    try:
                        for i in seq:
                            m = f(o)
                            a = bundle(o,G,m)[0][i].reshape(5,5,5)
                            tokens = np.where(a.sum(-1)>0,a.argmax(-1),-1)
                            plan.append(tokens)
                            o,r,term,trunc,info = b.step(np.r_[m,a.ravel()])
                            assert not term and (not trunc or len(plan)==H)
                            for j,route in enumerate(info['mappings'].values()):
                                assert np.array_equal(tokens[j,:len(route)], route)
                            reward += r
                    finally:
                        b.close()
                    plans.append(plan)
                    scores.append(reward)
                data.append((context(obs,motion),plans,scores))
            obs,_,term,trunc,_ = env.step(np.r_[motion,routes[1]])
            assert not term and not trunc
    finally:
        env.close()
    x,a,y = zip(*data)
    path = OUT/f'{seed}.npz'
    np.savez_compressed(path,x=x,a=np.asarray(a,np.int8),y=y)
    return dict(seed=seed,states=len(data),seconds=time.perf_counter()-start,sha=sha(path))


def prepare():
    OUT.mkdir(exist_ok=False,parents=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(7) as pool:
        results = list(pool.map(collect,range(870000,870021)))
    atomic_json(OUT/'data.json',dict(rows=results,seconds=time.perf_counter()-start,config=sha(CFG)))
    print(sum(r['states'] for r in results),time.perf_counter()-start)


if __name__ == '__main__' and sys.argv[1]=='collect':
    prepare()

MODES = ['mlp','transformer','diffusion','flow']
STEPS = 5


class Generator(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode=='transformer':
            self.project = nn.Linear(65,48)
            self.pos = nn.Parameter(torch.randn(1,30,48)*.2)
            self.layer = nn.TransformerEncoderLayer(48,4,96,dropout=0,batch_first=True)
            self.head = nn.Linear(48,25)
        else:
            self.net = nn.Sequential(nn.Linear(65 if mode=='mlp' else 966,160),
                nn.SiLU(),nn.Linear(160,160),nn.SiLU(),nn.Linear(160,750))

    def forward(self,x,z=None,t=None):
        if self.mode=='transformer':
            return self.head(self.layer(self.project(x)[:,None]+self.pos)).reshape(-1,150,5)
        if self.mode!='mlp':
            x = torch.cat([x,F.one_hot(z,6).flatten(1).float(),t],1)
        return self.net(x).reshape(-1,150,5)

    def sample(self,x):
        if self.mode in ('mlp','transformer'):
            prob = self(x).softmax(-1)[0]
            return torch.multinomial(prob,K,True).T
        z = torch.randint(5,(K,150))
        if self.mode=='diffusion':
            z.fill_(5)
        for i in range(STEPS):
            logits = self(x.expand(K,-1),z,torch.full((K,1),i/STEPS))
            target = torch.multinomial(logits.flatten(0,1).softmax(-1),1).view_as(z)
            # Reverse absorbing diffusion only fills masks. Uniform-source discrete
            # flow uses Euler jumps toward the conditional endpoint distribution.
            jump = torch.rand(z.shape)<1/(STEPS-i)
            if self.mode=='diffusion':
                jump &= z==5
            z = torch.where(jump,target,z)
        return z


def features(x,a):
    # Current-slot features only. The target is the six-slot return.
    pos = x[:,:10].view(-1,5,2)
    tasks = x[:,10:35].view(-1,5,5)
    work = x[:,35:60].view(-1,5,5)
    loads = (a*work[...,None]).sum((1,2))
    total = loads+x[:,60:]
    loc = torch.einsum('bijn,bnd->bijd',a,pos)
    orig = torch.cat([tasks[:,:,None,:2],loc[:,:,:-1]],2)
    dist = (loc-orig).norm(dim=-1)*a.sum(-1)
    return torch.cat([loads,total,total.amax(1,keepdim=True),total.std(1,keepdim=True),
        (loads*x[:,60:]).sum(1,keepdim=True),dist[:,:,0],dist[:,:,1:].sum(-1),
        (dist[:,:,1:]>0).float().sum(-1)],1)


def fit(seed):
    start = time.perf_counter()
    torch.manual_seed(seed)
    arrays = [np.load(OUT/f'{i}.npz') for i in range(870000,870021)]
    x,a,y = [torch.from_numpy(np.concatenate([d[k] for d in arrays])) for k in ('x','a','y')]
    a = a.long().flatten(2)
    y = y.float()
    mu,sd = x.mean(0),x.std(0).clamp(min=.01)
    c = (x-mu)/sd
    first = a[:,:,:25].reshape(-1,5,5)
    routes = F.one_hot(first.clamp(min=0),5).float()*(first>=0)[...,None]
    v = features(x.repeat_interleave(24,0),routes).view(len(x),24,-1)
    vm,vs = v.mean((0,1)),v.std((0,1)).clamp(min=.01)
    v = (v-vm)/vs
    rank = nn.Sequential(nn.Linear(28,64),nn.SiLU(),nn.Linear(64,1))
    opt = torch.optim.AdamW(rank.parameters(),lr=.002)
    for _ in range(500):
        b = torch.randint(len(x),(32,))
        pred = rank(v[b]).squeeze(-1)
        loss = ((pred-pred.mean(1,keepdim=True)-(y[b]-y[b].mean(1,keepdim=True))/3)**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    models = {}
    top = y.topk(4,1).indices
    for mode in MODES:
        torch.manual_seed(seed)
        net = Generator(mode)
        opt = torch.optim.AdamW(net.parameters(),lr=.002)
        rng = torch.Generator().manual_seed(seed)
        for _ in range(500):
            b = torch.randint(len(x),(32,),generator=rng)
            clean = a[b,top[b,torch.randint(4,(32,),generator=rng)]]
            t = torch.randint(STEPS,(32,1))/STEPS
            noise = torch.randint(5,clean.shape)
            if mode=='diffusion':
                noise.fill_(5)
            keep = (torch.rand(clean.shape)<t)&(clean>=0)
            z = torch.where(keep,clean,noise)
            target = clean.masked_fill(keep,-1) if mode=='diffusion' else clean
            loss = F.cross_entropy(net(c[b],z,t).flatten(0,1),target.flatten(),ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        models[mode] = net.eval()
    path = OUT/f'{seed}.pt'
    torch.save(dict(models=models,rank=rank.eval(),norm=(mu,sd,vm,vs)),path)
    return dict(seed=seed,seconds=time.perf_counter()-start,sha=sha(path))


if __name__=='__main__' and sys.argv[1]=='fit':
    with ProcessPoolExecutor(3) as pool:
        fits = list(pool.map(fit,[42,43,44]))
    atomic_json(OUT/'fit.json',dict(fits=fits))
    print(fits)


@torch.inference_mode()
def decide(mode, model, obs, motion):
    mu,sd,vm,vs = model['norm']
    x = torch.from_numpy(context(obs,motion))[None]
    c = ((x-mu)/sd).clamp(-8,8)
    if mode=='random':
        seq = torch.randint(5,(K,150))
    elif mode=='beam':
        # Exact width-K beam for independent MLP logits, batched by tree level.
        logits = model['models']['mlp'](c)[0].log_softmax(-1)
        scores, ids = logits.topk(5,1)
        ids = ids[...,None]
        while len(scores)>1:
            if len(scores)%2:
                scores = torch.cat([scores,torch.full_like(scores[:1],-torch.inf)])
                scores[-1,0]=0
                ids = torch.cat([ids,torch.zeros_like(ids[:1])])
            w = scores.size(1)
            scores, idx = (scores[::2,:,None]+scores[1::2,None,:]).flatten(1).topk(K,1)
            r = torch.arange(len(scores))[:,None]
            ids = torch.cat([ids[::2][r,idx//w],ids[1::2][r,idx%w]],-1)
        seq = ids[0,:,:150]
    else:
        seq = model['models'][mode].sample(c)
    mask = torch.from_numpy(obs['support']).bool()
    a = F.one_hot(seq[:,:25].reshape(K,5,5),5).float()*mask
    assert torch.equal(a.sum(-1),mask.any(-1).expand(K,-1,-1))
    values = model['rank']((features(x.expand(K,-1),a)-vm)/vs)
    return a[values.argmax()].numpy().ravel()


def decode(obs,motion,proposal):
    # Keep the sticky cost, prefer the proposed node within a small cost margin.
    x = context(obs,motion)
    pos, tasks = x[:10].reshape(5,2),x[10:35].reshape(5,5)
    work = x[60:].copy()
    cpu = x[35:60].reshape(5,5)
    vote = proposal.reshape(5,5,5)
    out = np.zeros_like(vote)
    for i in range(5):
        origin = tasks[i,:2]
        for j in range(5):
            mask = obs['support'][i,j].astype(bool)
            if not mask.any():
                break
            cost = cpu[i,j]+.35*work+(4 if j==0 else 1)*np.linalg.norm(pos-origin,axis=1)
            u = np.where(mask,cost-.10*vote[i,j],np.inf).argmin()
            out[i,j,u] = 1
            origin = pos[u]
            work[u] += cpu[i,j]
    return out.ravel()


def test(name):
    residual = sys.argv[1]=='residual'
    dest = OUT/'residual' if residual else OUT
    start = time.perf_counter()
    env = DynamicSFC(C)
    mode = name.split('_')[0]
    if name not in RULES and name!='zero':
        path = OUT/(name.split('_')[1]+'.pt')
        assert sha(path) in [f['sha'] for f in json.loads((OUT/'fit.json').read_text())['fits']]
        model = torch.load(path,map_location='cpu',weights_only=False)
    rows = []
    try:
        for seed in (range(873000,873050) if residual else range(871000,871050)):
            torch.manual_seed(seed)
            obs,_ = env.reset(seed=seed)
            f = HotspotFollower(G)
            row = dict(seed=seed,steps=0,reward=0.,energy=0.,latency=0.,completed=0,timeout=0,dropped=0,crash_failed=0)
            while True:
                if name in P['rules'] or name=='zero':
                    if name=='zero':
                        m = f(obs)
                        route = decode(obs,m,np.zeros(125,np.float32))
                        a = np.r_[m,route]
                        assert np.array_equal(a,action(obs,G,'track_sticky',lambda _:m))
                    else:
                        a = action(obs,G,name,f)
                else:
                    m = f(obs)
                    route = bundle(obs,G,m)[0][int(name[1:])] if name.startswith('w') else decide(mode,model,obs,m)
                    if residual and name not in RULES:
                        route = decode(obs,m,route)
                    a = np.r_[m,route]
                obs,r,term,trunc,info = env.step(a)
                row['steps']+=1
                row['reward']+=r
                for key in ('energy','latency','completed','timeout','dropped','crash_failed'):
                    row[key]+=info[key]
                if term or trunc:
                    break
            row.update(crash=bool(term),arrivals=len(env.episode_arrivals),sha=ledger_hash(env.episode_arrivals))
            assert sum(row[k] for k in ('completed','timeout','dropped','crash_failed'))==row['arrivals']
            rows.append(row)
    finally:
        env.close()
    atomic_json(dest/(name+'.json'),dict(rows=rows,seconds=time.perf_counter()-start))
    print(name,sum(r['completed'] for r in rows),flush=True)


RULES = P['rules']+['w'+str(i) for i in range(1,10)]
METHODS = MODES+['random','beam']
if __name__=='__main__' and sys.argv[1] in ('test','residual'):
    start = time.perf_counter()
    names = [m+'_'+str(s) for s in (42,43,44) for m in METHODS]+RULES
    dest = OUT
    if sys.argv[1]=='residual':
        dest = OUT/'residual'
        dest.mkdir(exist_ok=True)
        names = ['zero']+names
    names = [name for name in names if not (dest/(name+'.json')).exists()]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(test,names))
    atomic_json(dest/'time.json',dict(last_batch=names,seconds=time.perf_counter()-start))


def summarize():
    raw = {}
    ref = None
    for name in RULES+[m+'_'+str(s) for s in (42,43,44) for m in METHODS]:
        rows = json.loads((OUT/(name+'.json')).read_text())['rows']
        keys = [(r['seed'],r['sha'],r['arrivals']) for r in rows]
        if ref is None:
            ref = keys
        assert keys==ref and len(rows)==50
        raw[name] = np.array([[r[k] for k in ('completed','reward','steps','energy','latency','crash')] for r in rows])
    arrivals = np.array([r[2] for r in ref])
    for m in METHODS:
        raw[m] = np.mean([raw[f'{m}_{s}'] for s in (42,43,44)],axis=0)
    stats = {}
    for n,v in raw.items():
        done,reward,steps,energy,latency,crash = v.sum(0)
        stats[n] = dict(rate=100*done/arrivals.sum(),reward=reward/50,steps=steps/50,
            energy=energy/steps,latency=latency/done,crash=crash/50)
    best = max(RULES,key=lambda n:stats[n]['rate'])
    idx = np.random.default_rng(42).integers(50,size=(5000,50))
    ci = {}
    for m in METHODS:
        for other in [best,'mlp','transformer']:
            delta = raw[m][:,0]-raw[other][:,0]
            ci[m+'-'+other] = np.percentile(100*delta[idx].sum(1)/arrivals[idx].sum(1),[2.5,97.5]).tolist()
    atomic_json(OUT/'summary.json',dict(best=best,arrivals=int(arrivals.sum()),stats=stats,paired_ci=ci))
    print(best,arrivals.sum())
    for n in RULES+METHODS:
        print(n,*[round(i,4) for i in stats[n].values()])
    print(ci['diffusion-mlp'],ci['flow-mlp'])


if __name__=='__main__' and sys.argv[1] in ('summary','summary2'):
    if sys.argv[1]=='summary2':
        OUT = OUT/'residual'
    summarize()


@torch.inference_mode()
def audit():
    start = time.perf_counter()
    models = []
    for fit_info in json.loads((OUT/'fit.json').read_text())['fits']:
        path = OUT/f"{fit_info['seed']}.pt"
        assert sha(path)==fit_info['sha']
        models.append(torch.load(path,map_location='cpu',weights_only=False))
    env = DynamicSFC(C)
    rows = []
    torch.manual_seed(1200)
    try:
        for seed in range(872000,872010):
            obs,_ = env.reset(seed=seed)
            f = HotspotFollower(G)
            for t in range(80):
                m = f(obs)
                base = action(obs,G,'track_sticky',lambda _:m)
                if t%4==0:
                    x = torch.from_numpy(context(obs,m))[None]
                    actions = [base[10:]]+[decide(mode,model,obs,m) for mode in METHODS for model in models]
                    a = torch.from_numpy(np.stack(actions)).float().reshape(-1,5,5,5)
                    z = features(x.expand(len(a),-1),a)
                    metrics = torch.stack([z[:,13:18].sum(1)*500,z[:,23:].sum(1),z[:,11],z[:,10]],1)
                    rows.append(dict(seed=seed,step=t,tasks=int(a[0,:,0].sum()),values=metrics.tolist()))
                obs,_,term,trunc,_ = env.step(base)
                assert not term
    finally:
        env.close()
    means = np.mean([r['values'] for r in rows],0)
    means[:,:2] /= np.mean([r['tasks'] for r in rows])
    stats = dict(zip(['track_sticky']+METHODS,np.vstack([means[0],means[1:].reshape(-1,3,4).mean(1)]).tolist()))
    print(stats)
    atomic_json(OUT/'audit.json',dict(metrics=['upload_horizontal_m','hops','load_sd_s','load_max_s'],
        means=stats,rows=rows,seconds=time.perf_counter()-start))


if __name__=='__main__' and sys.argv[1]=='audit':
    audit()

