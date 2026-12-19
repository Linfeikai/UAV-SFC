"""Six rules per plan. Never use future observations to rank a plan."""
import dual_chunk as dc
from dual_chunk import (C,G,CFG,P,ROOT,context,features,sha,atomic_json,bundle,
    torch,nn,F,np,time,sys,json,ProcessPoolExecutor,RULES)
from scripts.v2_value import evaluate

DEST = ROOT/'experiments/research_20261218/dual_graph_v1'
TRAIN = range(875000,875063)
TEST = [876000,876050]
SEEDS = [42,43,44]


def collect(seed):
    dc.OUT = DEST
    return dc.collect(seed)


if __name__=='__main__' and sys.argv[1]=='collect':
    DEST.mkdir(exist_ok=False)
    start = time.perf_counter()
    with ProcessPoolExecutor(7) as pool:
        results = list(pool.map(collect,TRAIN))
    atomic_json(DEST/'data.json',dict(rows=results,seconds=time.perf_counter()-start,config=sha(CFG)))
    print(sum(r['states'] for r in results),time.perf_counter()-start)


def dataset():
    data = json.loads((DEST/'data.json').read_text())
    assert data['config']==sha(CFG)
    rows = []
    for info in data['rows']:
        seed = info['seed']
        path = DEST/f'{seed}.npz'
        assert sha(path)==info['sha']
        with np.load(path) as d:
            # dc.collect consumes only these random draws, in state order.
            rng = np.random.default_rng(seed)
            for x,a,y in zip(d['x'],d['a'],d['y']):
                seq = np.vstack([np.arange(10)[:,None]*np.ones((1,6),int),
                                 rng.integers(10,size=(14,6))])
                assert np.array_equal(a[:,0],a[seq[:,0],0])
                rows.append((x,a[:10,0],seq,y))
    x,a,s,y = [torch.from_numpy(np.stack(col)) for col in zip(*rows)]
    return x,(a[...,None]==torch.arange(5)).float(),s,y.float()


def graph(x,a):
    # Directed VNF chain edges routed onto UAV nodes. Aggregate incoming and
    # outgoing radio distance, uplink distance and computation per node.
    pos = x[:,:10].reshape(-1,5,2)
    tasks = x[:,10:35].reshape(-1,5,5)
    cpu = x[:,35:60].reshape(-1,5,5)
    base = x[:,60:]
    loads = (a*cpu[:,None,:,:,None]).sum((2,3))
    loc = a@pos[:,None,None]
    dist = (loc[:,:,:,1:]-loc[:,:,:,:-1]).norm(dim=-1)*a[:,:,:,1:].sum(-1)
    upload = (loc[:,:,:,0]-tasks[:,None,:,:2]).norm(dim=-1)
    nodes = torch.stack([base[:,None].expand_as(loads),loads,loads+base[:,None],
        (a[:,:,:,0]*upload[...,None]).sum(2),
        (a[:,:,:,1:]*dist[...,None]).sum((2,3)),
        (a[:,:,:,:-1]*dist[...,None]).sum((2,3)),
        a.sum((2,3))/5],-1)
    return nodes


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(7,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU())

    def forward(self,nodes):
        h = self.message(nodes)
        return torch.cat([h.mean(2),h.amax(2)],-1)


class Proposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Sequential(nn.Linear(320+66,128),nn.SiLU(),nn.Linear(128,60))

    def forward(self,h,z):
        return self.head(torch.cat([h,F.one_hot(z,11).float().flatten(1)],1)).view(-1,6,10)


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Sequential(nn.Linear(32+60,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,nodes,seq,full):
        emb = self.enc(nodes)
        first = emb[torch.arange(len(nodes))[:,None],seq[:,:,0]]
        codes = F.one_hot(seq,10).float()
        if not full:
            codes[:,:,1:] = 0
        return self.head(torch.cat([first,codes.flatten(2)],2)).squeeze(-1)


def fit(seed):
    start = time.perf_counter()
    x,a,s,y = dataset()
    nodes = graph(x,a)
    mu,sd = nodes.mean((0,1,2)),nodes.std((0,1,2)).clamp(min=.02)
    nodes = (nodes-mu)/sd
    top = y.topk(4,1).indices
    saved = dict(mu=mu,sd=sd)
    for mode in ('direct','diff','first','full'):
        torch.manual_seed(seed)
        generator = mode in ('direct','diff')
        model = Proposer() if generator else Rank()
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        rng = torch.Generator().manual_seed(seed)
        for i in range(600):
            b = torch.randint(len(x),(32,),generator=rng)
            if generator:
                target = s[b,top[b,torch.randint(4,(32,),generator=rng)]]
                mask = torch.rand(32,6)<torch.randint(1,7,(32,1))/6
                if mode=='direct':
                    mask.fill_(True)
                mask[0].fill_(True)
                logits = model(model.enc(nodes[b]).flatten(1),target.masked_fill(mask,10))
                loss = F.cross_entropy(logits[mask],target[mask])
            else:
                pred = model(nodes[b],s[b],mode=='full')
                loss = ((pred-pred.mean(1,keepdim=True)-(y[b]-y[b].mean(1,keepdim=True))/3)**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        saved[mode] = model.state_dict()
    path = DEST/f'{seed}.pt'
    torch.save(saved,path)
    return dict(seed=seed,seconds=time.perf_counter()-start,sha=sha(path))


if __name__=='__main__' and sys.argv[1]=='fit':
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(fit,SEEDS))
    atomic_json(DEST/'fit.json',dict(rows=results))
    print(results)


class Policy:
    def __init__(self,mode,seed,full):
        self.mode,self.full = mode,full
        path = DEST/f'{seed}.pt'
        assert sha(path)==next(r['sha'] for r in json.loads((DEST/'fit.json').read_text())['rows'] if r['seed']==seed)
        ck = torch.load(path,map_location='cpu',weights_only=True)
        self.mu,self.sd = ck['mu'],ck['sd']
        self.rank = Rank().eval()
        self.rank.load_state_dict(ck['full' if full else 'first'])
        if mode!='random':
            self.gen = Proposer().eval()
            self.gen.load_state_dict(ck[mode])

    def reset(self,seed):
        torch.manual_seed(seed)

    @torch.inference_mode()
    def route(self,obs,g,motion,default,ctx):
        routes = bundle(obs,g,motion)[0]
        a = torch.from_numpy(routes).reshape(1,10,5,5,5)
        x = torch.from_numpy(context(obs,motion))[None]
        nodes = (graph(x,a)-self.mu)/self.sd
        if self.mode=='random':
            z = torch.randint(10,(7,6))
        else:
            h = self.gen.enc(nodes).flatten(1).expand(7,-1)
            z = torch.full((7,6),10)
            for remaining in range(6,0,-1):
                logits = self.gen(h,z)
                new = torch.multinomial(logits.reshape(-1,10).softmax(-1),1).reshape_as(z)
                if self.mode=='direct':
                    z = new
                    break
                jump = (z==10)&(torch.rand(7,6)<1/remaining)
                z = torch.where(jump,new,z)
        seq = torch.cat([torch.zeros((1,6),dtype=torch.long),z])
        best = self.rank(nodes,seq[None],self.full).argmax()
        return routes[seq[best,0].item()]


def job(name):
    policy = None
    if name not in RULES:
        mode,label,seed = name.split('_')
        policy = Policy(mode,int(seed),label=='full')
    dest = DEST
    if sys.argv[1]=='static':
        import scripts.v2_value as ev
        ev.HotspotFollower = lambda *args,**kwargs: lambda obs: np.zeros(10,np.float32)
        dest = DEST/'static'
    result = evaluate(name,dict(P,test=TEST),C,G,policy)
    atomic_json(dest/(name+'.json'),result)
    print(name,round(result['rate'],3),flush=True)


METHODS = [m+'_'+l for m in ('diff','direct','random') for l in ('first','full')]
NAMES = [m+'_'+str(i) for i in SEEDS for m in METHODS]+RULES
if __name__=='__main__' and sys.argv[1]=='test':
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(job,[n for n in NAMES if not (DEST/(n+'.json')).exists()]))


if __name__=='__main__' and sys.argv[1]=='static':
    (DEST/'static').mkdir(exist_ok=True)
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(job,[n for n in NAMES if n not in P['rules'] and not (DEST/'static'/(n+'.json')).exists()]))


def report(static=False):
    dest = DEST/'static' if static else DEST
    runs = {n:json.loads(((DEST if n in P['rules'] else dest)/(n+'.json')).read_text()) for n in NAMES}
    if static:
        for n in RULES[6:]:
            runs['moving_'+n] = json.loads((DEST/(n+'.json')).read_text())
    assert len({tuple((r['seed'],r['sha'],r['arrivals']) for r in d['rows']) for d in runs.values()})==1
    rows = runs['nearest']['rows']
    assert [r['seed'] for r in rows]==list(range(*TEST))
    arrivals = np.array([r['arrivals'] for r in rows])
    best = max([n for n in runs if n in RULES or n.startswith('moving_')],key=lambda n:runs[n]['rate'])
    stats = {n:{k:d[k] for k in ('rate','reward','steps','crash','energy','latency')} for n,d in runs.items()}
    done = {n:np.array([r['completed'] for r in d['rows']]) for n,d in runs.items()}
    for m in METHODS:
        names = [m+'_'+str(i) for i in SEEDS]
        stats[m] = {k:np.mean([stats[n][k] for n in names]) for k in stats[best]}
        done[m] = np.mean([done[n] for n in names],0)
    idx = np.random.default_rng(107).integers(len(rows),size=(5000,len(rows)))
    comparisons = {}
    for m in METHODS:
        for ref in [best,'direct_full','random_full',m.split('_')[0]+'_first']:
            if ref==m:
                continue
            delta = done[m]-done[ref]
            ci = 100*delta[idx].sum(1)/arrivals[idx].sum(1)
            comparisons[m+'-'+ref] = [100*delta.sum()/arrivals.sum(),*np.percentile(ci,[2.5,97.5])]
    result = dict(best=best,stats=stats,paired=comparisons,arrivals=int(arrivals.sum()),test=TEST)
    atomic_json(dest/'summary.json',result)
    print(best,result['arrivals'])
    for n in [best,*METHODS]:
        print(n,*[round(v,4) for v in stats[n].values()])
    for k,v in comparisons.items():
        if k.startswith('diff_full'):
            print(k,np.round(v,3))


if __name__=='__main__' and sys.argv[1] in ('report','static_report'):
    report(sys.argv[1]=='static_report')


def checks():
    x,a,s,y = dataset()
    p = torch.tensor([3,0,2,4,1])
    xp = x.clone()
    xp[:,:10] = x[:,:10].view(-1,5,2)[:,p].flatten(1)
    xp[:,60:] = x[:,60:][:,p]
    nodes = graph(x,a)
    torch.testing.assert_close(graph(xp,a[...,p]),nodes[:,:,p])
    for seed in SEEDS:
        policy = Policy('direct',seed,False)
        g = (nodes[:12]-policy.mu)/policy.sd
        first = policy.rank(g,s[:12],False)
        torch.testing.assert_close(first,policy.rank(g[:,:,p],s[:12],False))
        alt = s[:12].clone()
        alt[:,:,1:] = (alt[:,:,1:]+1)%10
        torch.testing.assert_close(first,policy.rank(g,alt,False))
        full = Policy('direct',seed,True).rank
        assert not torch.allclose(full(g,s[:12],True),full(g,alt,True))
    print('Permutation and suffix checks passed')


if __name__=='__main__' and sys.argv[1]=='checks':
    checks()

