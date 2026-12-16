"""Head-to-head on new tasks with frozen 900-update acceptance gates."""
from run_v2_updates import DEST as GATES,SRC,read,sha,setup,atomic_json,evaluate,sys,time,subprocess,concurrent,report
from run_v2_local import generator,Gate,features
from algos.v2_edit_generator import Proposer,options,edit,fit,torch,np

DEST=SRC.parent/'v2_edit_v1'


class Local(Gate):
    def __init__(self,s,mode,p):
        super().__init__(s,mode,None,p,GATES)
        file=DEST/s/'edits.pt';assert sha(file)==read(DEST/s/'edit_fit.json')['sha256']
        self.propose=Proposer(torch.load(file,map_location='cpu',weights_only=False),mode)

    @torch.no_grad()
    def route(self,obs,g,m,base,ctx):
        self.t+=1;ids,x=options(obs,g,m,base)
        self.sizes.append(1+min(3,len(ids)))
        if not len(ids):return base
        selected=self.propose(x)
        plans=[edit(base,i) for i in ids[selected]]
        actual=features(obs,g,m,base,plans)
        if self.t==0:np.testing.assert_allclose(actual,x[selected],atol=1e-5)
        scores=self.net(torch.from_numpy((actual-self.mu)/self.std)).flatten()
        if scores.max()<=self.margin:return base
        self.changes.append(self.t);return plans[int(scores.argmax())]


def worker(job):
    torch.set_num_threads(1);p=read(DEST/'protocol.json');_,c,g=setup()
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    s,mode=job.split('_');d=DEST/s
    if mode=='fit':
        start=time.perf_counter();path=SRC/s/'labels.npz'
        assert sha(path)==read(GATES/s/'fit.json')['labels']
        with np.load(path) as data:
            assert set(data['rows'][:,0])==set(range(*p['training'][s]))
            weights,stats=fit(data,int(s),p['edit_steps'])
        torch.save(weights,d/'edits.pt')
        atomic_json(d/'edit_fit.json',dict(**stats,sha256=sha(d/'edits.pt'),labels=sha(path),seconds=time.perf_counter()-start))
        return
    if mode in ['random','legacy']:
        gate=Gate(s,'diffusion' if mode=='legacy' else mode,generator(s,p),p,GATES)
    else:gate=Local(s,mode,p)
    assert gate.h==p['gates'][s]
    name=mode+'_fixed';res=evaluate(name,p,c,g,gate)
    for row in res['rows']:row['changed_vs_w0']=row.pop('changed')
    res.update(model_sha256=p['models'][s],gate_sha256=gate.h,mean_candidates=float(np.mean(gate.sizes)),
               edit_sha256=sha(d/'edits.pt') if mode in ['diffusion','mlp'] else None,
               switches=sum(len(r['changes_vs_w1']) for r in res['rows']))
    atomic_json(d/(name+'.json'),res)


def launch():
    start=time.perf_counter();p=read(GATES/'protocol.json')
    p.update(version=DEST.name,test=[863000,863100],modes=['diffusion','mlp','random','legacy'],scorers=['fixed'],
             gates={s:read(GATES/s/'fit.json')['gate'] for s in p['training']},edit_steps=900,
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Compare top 3 unique edits. Shared fixed .2 gate. Legacy models hashes in models; actual new proposer hashes in edit_fit. Each fit >= strongest rule +0.5pp, no lower reward, crash <=5%.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:(DEST/s).mkdir()
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        fits=[pool.submit(run,s+'_fit') for s in p['training']]
        jobs=[pool.submit(run,'r'+str(i)) for i in range(4)]
        for f in fits:f.result()
        jobs.extend(pool.submit(run,s+'_'+mode) for mode in p['modes'] for s in p['training'])
        for f in jobs:f.result()
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    report(DEST,[(a+'_fixed',b+'_fixed') for a,b in [('diffusion','mlp'),('diffusion','random'),('diffusion','legacy'),('mlp','random'),('legacy','random')]])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
