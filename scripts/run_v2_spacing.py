"""Frozen diffusion schedulers. No access to future outcomes at inference."""
from run_v2_count import DEST as SRC,REF,OUT,setup,sha,read,evaluate,report,atomic_json,np,time,subprocess,sys,concurrent

DEST=SRC.parent/'v2_spacing_v1'


class Scheduler:
    def __init__(self,selector,phase,prob):
        self.selector,self.phase,self.prob=selector,phase,prob

    def reset(self,seed):
        self.changes=[]
        self.t=-1
        self.rng=np.random.default_rng([94217,seed])

    def __call__(self,routes,x,ctx):
        self.t+=1
        if self.phase=='gap' and self.changes and self.t-self.changes[-1]<=5:return 1
        if self.phase=='thin' and self.rng.random()>=self.prob:return 1
        i=self.selector(routes,x,ctx)
        if i!=1:self.changes.append(self.t)
        return i


def worker(job):
    p=read(DEST/'protocol.json');_,c,g=setup()
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    import torch
    from algos.v2_value_policy import networks,Selector
    torch.set_num_threads(1)
    s,phase=job.split('_');file=OUT/s/'models.pt'
    assert sha(file)==p['models'][s]
    data=torch.load(file,map_location='cpu',weights_only=False)
    for mode in p['modes']:
        d=(REF if mode=='reward' else SRC)/s
        meta=read(d/'fit.json');h=sha(d/'rank.pt');assert h==meta['sha256']==p['ranks'][s][mode]
        rank=torch.load(d/'rank.pt',map_location='cpu',weights_only=False)
        nets=networks(int(s));stats=dict(x=rank['x'],ctx=data['stats']['ctx'])
        for k in ('diffusion','six'):
            nets[k].load_state_dict(rank['weights'] if k=='six' else data['weights'][k]);nets[k].eval()
        margin=2. if mode=='reward' else meta['thresholds']['diffusion']
        sel=Selector(nets,stats,'diffusion','six',3,1,margin)
        pol=Scheduler(sel,phase,p['prob'][s][mode]);name=mode+'_'+phase
        result=evaluate(name,p,c,g,pol)
        for row in result['rows']:
            row['changed_vs_w0']=row.pop('changed')
            if phase=='gap':assert all(np.diff(row['changes_vs_w1'])>=6)
        assert sel.switches==sum(len(r['changes_vs_w1']) for r in result['rows'])
        result.update(model_sha256=sha(file),rank_sha256=h,mean_candidates=float(np.mean(sel.sizes)),
                      margin=margin,switches=sel.switches,switch_rate=sel.switches/sum(r['steps'] for r in result['rows']))
        atomic_json(DEST/s/(name+'.json'),result)


def launch():
    start=time.perf_counter();p,_,_=setup();old=read(SRC/'summary.json')['results']
    modes=['reward','matched'];ref={s:{m:old[s]['diffusion_'+m] for m in modes} for s in old}
    p.update(version=DEST.name,test=[852000,852100],modes=modes,scorers=['free','gap','thin'],
             prob={s:{m:1/(1+5*v['switch_rate']) for m,v in group.items()} for s,group in ref.items()},
             ranks={s:{m:v['rank_sha256'] for m,v in group.items()} for s,group in ref.items()},
             models={s:read(OUT/s/'fit.json')['sha256'] for s in p['training']},
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Diffusion only. Primary: matched gap vs free and thin. Secondary: reward. Thin eligibility estimated from past free rate assuming iid proposals. No tuning. Each fit >= strongest rule +0.5pp, reward >= rule and crash <=5%.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:(DEST/s).mkdir()
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    jobs=['r'+str(i) for i in range(4)]+[s+'_'+k for k in p['scorers'] for s in p['training']]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(run,jobs))
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    report(DEST,[(m+'_gap',m+'_'+b) for m in modes for b in ['free','thin']])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
