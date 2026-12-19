"""Isolate label quality with ten fixed joint proposals and identical rank networks."""
from dual_chunk import (OUT,CFG,P,C,G,RULES,features,context,bundle,torch,nn,F,np,json,
    ProcessPoolExecutor,atomic_json,sha,time)
from scripts.v2_value import evaluate

DEST = OUT/'rank'


class Policy:
    @torch.no_grad()
    def route(self,obs,g,motion,default,ctx):
        proposals = bundle(obs,g,motion)[0]
        x = torch.from_numpy(context(obs,motion))[None].expand(10,-1)
        v = features(x,torch.from_numpy(proposals).reshape(-1,5,5,5))
        return proposals[self.net((v-self.mu)/self.sd).argmax().item()]


def job(name):
    start = time.perf_counter()
    p = dict(P,test=[874000,874050])
    if name in RULES:
        result = evaluate(name,p,C,G)
    else:
        label,seed = name.split('_')
        torch.manual_seed(int(seed))
        rows = json.loads((OUT/'credit.json').read_text())['rows']
        y = torch.tensor([r[label][:10] for r in rows])
        ds = [np.load(OUT/f'{s}.npz') for s in range(870000,870021)]
        x = torch.from_numpy(np.concatenate([d['x'] for d in ds]))
        a = torch.tensor(np.concatenate([d['a'][:,:10,0] for d in ds]),dtype=torch.long)
        a = (a[...,None]==torch.arange(5)).float().reshape(-1,5,5,5)
        v = features(x.repeat_interleave(10,0),a).reshape(len(x),10,-1)
        model = Policy()
        model.mu,model.sd = v.mean((0,1)),v.std((0,1)).clamp(min=.01)
        v = (v-model.mu)/model.sd
        model.net = nn.Sequential(nn.Linear(28,64),nn.SiLU(),nn.Linear(64,1))
        opt = torch.optim.AdamW(model.net.parameters(),lr=.002)
        for _ in range(500):
            b = torch.randint(len(x),(32,))
            pred = model.net(v[b]).squeeze(-1)
            loss = ((pred-pred.mean(1,keepdim=True)-(y[b]-y[b].mean(1,keepdim=True))/3)**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        path = DEST/(name+'.pt')
        torch.save((model.net.state_dict(),model.mu,model.sd),path)
        result = evaluate(name,p,C,G,model)
        result['sha256'] = sha(path)
    result['elapsed'] = time.perf_counter()-start
    atomic_json(DEST/(name+'.json'),result)
    print(name,result['rate'],flush=True)


if __name__=='__main__':
    DEST.mkdir(exist_ok=False)
    names = [f'{l}_{i}' for l in ['original','fixed'] for i in (42,43,44)]+RULES
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(job,names))
    data = {n:json.loads((DEST/(n+'.json')).read_text()) for n in names}
    assert len({tuple((r['seed'],r['sha'],r['arrivals']) for r in d['rows']) for d in data.values()})==1
    stats = {n:{k:d[k] for k in ('rate','reward','steps','energy','latency','crash')} for n,d in data.items()}
    for l in ['original','fixed']:
        stats[l] = {k:np.mean([stats[f'{l}_{i}'][k] for i in (42,43,44)]) for k in stats['nearest']}
    best = max(RULES,key=lambda n:stats[n]['rate'])
    print(best,stats[best],stats['original'],stats['fixed'])
    atomic_json(DEST/'summary.json',dict(stats=stats,best=best,config=sha(CFG)))
