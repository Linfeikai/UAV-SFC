"""Single supported VNF edits: frozen diffusion vs uniform, shared acceptance network."""
from v2_value import OUT,setup,sha,evaluate,atomic_json,np,time,subprocess,sys,concurrent,DynamicSFC,HotspotFollower,bundle
from report_v2_value import read,report
from probe_v2_routes import propose,rollout,networks,torch
from algos.hotspot_controllers import predicted_observation
from torch import nn

DEST=OUT.parents[1]/'research_20261216/v2_local_v1'


def uniform(support,base,rng):
    ids=np.flatnonzero(support.ravel().astype(bool)&(base==0));plans=[]
    for idx in rng.choice(ids,min(len(ids),3),replace=False):
        r=base.copy();r.reshape(25,5)[idx//5]=0;r[idx]=1;plans.append(r)
    return plans


def features(obs,g,m,base,plans):
    state=predicted_observation(obs,m,g)['state'];pos=state[:50].reshape(5,10)[:,:2]
    off=50+3*g.grid_res**2;tasks=state[off:off+25].reshape(5,5)
    cpu=obs['placement_context'].reshape(5,5,6)[:,:,:5]*(g.slot_duration-g.dt_fly)
    a=base.reshape(5,5,5);work=obs['backlog_s']+(cpu*a).sum((0,1));out=[]
    for r in plans:
        v=r.reshape(5,5,5);i,j,u=np.argwhere(v>a)[0];o=a[i,j].argmax();n=int(a[i].sum())
        prev=tasks[i,:2] if j==0 else pos[a[i,j-1].argmax()]
        nxt=pos[a[i,j+1].argmax()] if j+1<n else None
        co,cu=cpu[i,j,[o,u]];w=work.copy();w[o]-=co;w[u]+=cu
        def link(k):return [np.linalg.norm(prev-pos[k]),0 if nxt is None else np.linalg.norm(nxt-pos[k])]
        out.append(np.r_[i,j,n,j==0,j==n-1,tasks[i,2:],co,cu,cu-co,link(o),link(u),
                         obs['backlog_s'][[o,u]],work[[o,u]],work.max(),w.max()-work.max(),w.std()-work.std(),(cpu[i]*a[i]).sum()])
    return np.asarray(out,np.float32)


def generator(s,p):
    path=OUT/s/'models.pt';assert sha(path)==p['models'][s]
    data=torch.load(path,map_location='cpu',weights_only=False);net=networks(int(s))['diffusion']
    net.load_state_dict(data['weights']['diffusion']);return net.eval(),data['stats']['ctx']


def collect(s,p,c,g,model,root=DEST,prior=None):
    start=time.perf_counter();env=DynamicSFC(c);rows=[];X=[];Y=[];d=root/s
    if prior is not None:
        path=prior/s/'labels.npz'
        assert sha(path)==read(prior/s/'fit.json')['labels']
        with np.load(path) as data:
            rows.extend(data['rows'].tolist());X.extend(data['x']);Y.extend(data['y'])
    try:
        for seed in range(*p['sample'][s]):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.);rng=np.random.default_rng([int(s),seed])
            for t in range(75):
                m=f(obs);routes,_,ctx=bundle(obs,g,m);base=routes[1]
                if t%4==seed%4:
                    diff=propose(ctx,obs['support'],base,*model)[1];rand=uniform(obs['support'],base,rng)
                    assert len(diff)==len(rand)
                    plans=diff+rand;values={}
                    for r in [base]+plans:
                        if r.tobytes() not in values:values[r.tobytes()]=rollout(env,f,g,m,r)
                    y=[values[r.tobytes()]-values[base.tobytes()] for r in plans]
                    rows.append([seed,t,len(X),len(diff)])
                    if plans:X.extend(features(obs,g,m,base,plans));Y.extend(y)
                obs,*_=env.step(np.r_[m,base])
    finally:env.close()
    x=np.stack(X);y=np.asarray(Y,np.float32);path=d/'labels.npz';np.savez_compressed(path,x=x,y=y,rows=rows)
    print(s,'collected',len(x),flush=True);elapsed=time.perf_counter()-start
    mu=x.mean(0);std=x.std(0).clip(.01);z=torch.from_numpy((x-mu)/std);target=torch.from_numpy(y)
    torch.manual_seed(int(s));net=network(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(p['updates']):
        idx=torch.randint(len(x),(64,));loss=(net(z[idx]).flatten()-target[idx]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(mu=mu,std=std,weights=net.state_dict()),d/'gate.pt')
    atomic_json(d/'fit.json',dict(states=len(rows),examples=len(y),collect_seconds=elapsed,seconds=time.perf_counter()-start,labels=sha(path),gate=sha(d/'gate.pt')))


def network(dim):return nn.Sequential(nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))


class Gate:
    def __init__(self,s,mode,model,p,root=None):
        self.s,self.mode,self.model,self.margin=int(s),mode,model,p['margin'];self.sizes=[]
        d=(root or DEST)/s;self.h=sha(d/'gate.pt');assert self.h==read(d/'fit.json')['gate']
        a=torch.load(d/'gate.pt',map_location='cpu',weights_only=False);self.mu,self.std=a['mu'],a['std']
        self.net=network(len(self.mu));self.net.load_state_dict(a['weights']);self.net.eval()

    def reset(self,seed):self.rng=np.random.default_rng([self.s,seed]);self.changes=[];self.t=-1

    @torch.no_grad()
    def route(self,obs,g,m,base,ctx):
        self.t+=1
        plans=uniform(obs['support'],base,self.rng) if self.mode=='random' else propose(ctx,obs['support'],base,*self.model)[1]
        self.sizes.append(len(plans)+1)
        if not plans:return base
        x=features(obs,g,m,base,plans);scores=self.net(torch.from_numpy((x-self.mu)/self.std)).flatten()
        if scores.max()<=self.margin:return base
        self.changes.append(self.t);return plans[int(scores.argmax())]


def worker(job):
    torch.set_num_threads(1);p=read(DEST/'protocol.json');_,c,g=setup()
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    s,mode=job.split('_');model=generator(s,p)
    if mode=='fit':return collect(s,p,c,g,model)
    gate=Gate(s,mode,model,p);name=mode+'_local';res=evaluate(name,p,c,g,gate)
    for row in res['rows']:row['changed_vs_w0']=row.pop('changed')
    res.update(model_sha256=p['models'][s],gate_sha256=gate.h,mean_candidates=float(np.mean(gate.sizes)),switches=sum(len(r['changes_vs_w1']) for r in res['rows']))
    atomic_json(DEST/s/(name+'.json'),res)


def launch():
    start=time.perf_counter();p,_,_=setup();p['generator_training']=p.pop('training')
    sample={str(i):[854000+100*(i-42),854016+100*(i-42)] for i in range(42,45)}
    p.update(version=DEST.name,training=sample,sample=sample,test=[855000,855100],modes=['diffusion','random'],scorers=['local'],margin=.2,updates=300,
             models={s:read(OUT/s/'fit.json')['sha256'] for s in sample},source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Shared gate per seed. Six-step undiscounted completion gain vs W1. Up to three distinct edits per proposer. >= strongest rule +0.5pp, no lower reward, crash <=5% each fit.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in sample:(DEST/s).mkdir()
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        fits={pool.submit(run,s+'_fit'):s for s in sample};jobs=[pool.submit(run,'r'+str(i)) for i in range(4)]
        for f in concurrent.futures.as_completed(fits):
            f.result();jobs.extend(pool.submit(run,fits[f]+'_'+k) for k in p['modes'])
        for f in jobs:f.result()
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start));report(DEST,[('diffusion_local','random_local')])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
