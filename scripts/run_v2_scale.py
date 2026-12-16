"""Paired size and sequential-edit ablations on untouched V2 episodes."""
from run_v2_local import (DEST as OLD,setup,sha,read,collect,Gate,features,uniform,propose,generator,
                          torch,np,atomic_json,evaluate,report,sys,time,subprocess,concurrent)

DEST=OLD.parent/'v2_scale_v1'


class Two(Gate):
    def __init__(self,*args):
        super().__init__(*args);self.doubles=0

    @torch.no_grad()
    def route(self,obs,g,m,base,ctx):
        self.t+=1
        plans=uniform(obs['support'],base,self.rng) if self.mode=='random' else propose(ctx,obs['support'],base,*self.model)[1]
        self.sizes.append(1+len(plans));current=base
        for step in range(2):
            if not plans:break
            x=features(obs,g,m,current,plans)
            scores=self.net(torch.from_numpy((x-self.mu)/self.std)).flatten()
            if scores.max()<=self.margin:break
            current=plans[int(scores.argmax())]
            if step:
                self.doubles+=1;break
            self.changes.append(self.t)
            # Apply each remaining single edit on top of the first, excluding conflicts.
            updated=[]
            for plan in plans:
                idx=plan!=base
                if np.any(idx & (current!=base)):continue
                r=current.copy();r[idx]=plan[idx];updated.append(r)
            plans=updated
        assert (current<=obs['support'].ravel()).all()
        assert np.array_equal(current.reshape(25,5).sum(1),base.reshape(25,5).sum(1))
        assert np.count_nonzero(current!=base) in (0,2,4)
        return current


def worker(job):
    torch.set_num_threads(1);p=read(DEST/'protocol.json');_,c,g=setup()
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    s,phase=job.split('_');model=generator(s,p)
    if phase=='fit':return collect(s,p,c,g,model,DEST,OLD)
    for mode in p['modes']:
        gate=(Two if phase=='two' else Gate)(s,mode,model,p,OLD if phase=='old' else DEST)
        name=mode+'_'+phase;res=evaluate(name,p,c,g,gate)
        for row in res['rows']:row['changed_vs_w0']=row.pop('changed')
        res.update(model_sha256=p['models'][s],gate_sha256=gate.h,mean_candidates=float(np.mean(gate.sizes)),
                   switches=sum(len(r['changes_vs_w1']) for r in res['rows']),doubles=getattr(gate,'doubles',0))
        atomic_json(DEST/s/(name+'.json'),res)


def launch():
    start=time.perf_counter();p=read(OLD/'protocol.json');sample={s:[hi,hi+32] for s,(_,hi) in p['training'].items()}
    p.update(version=DEST.name,training={s:[lo,hi+32] for s,(lo,hi) in p['training'].items()},sample=sample,
             test=[858000,858100],scorers=['old','large','two'],source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Primary: large vs old, two vs large. Same 300 updates, margin .2. Second edit rescored on modified plan, no joint labels. Three initial alternatives; up to two extra conditional scores. Compare both proposers. Each seed >=best rule +.5pp, reward >= rule, crash <=5%.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in sample:(DEST/s).mkdir()
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        fits={pool.submit(run,s+'_fit'):s for s in sample}
        jobs=[pool.submit(run,'r'+str(i)) for i in range(4)]+[pool.submit(run,s+'_old') for s in sample]
        for f in concurrent.futures.as_completed(fits):
            f.result();jobs.extend(pool.submit(run,fits[f]+'_'+k) for k in ['large','two'])
        for f in jobs:f.result()
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    pairs=[(m+'_'+a,m+'_'+b) for m in p['modes'] for a,b in [('large','old'),('two','large'),('two','old')]]
    report(DEST,pairs+[('diffusion_'+k,'random_'+k) for k in p['scorers']])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
