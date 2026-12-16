"""Compare six-slot task counts and discounted return with matched W1 trajectories."""
from v2_value import OUT,setup,sha,collect,evaluate,atomic_json,np,time,subprocess,sys,concurrent
from report_v2_value import read,report

REF=OUT.parent/'v2_w1_rank_v1'
DEST=OUT.parents[1]/'research_20261216/v2_count_v1'


def worker(job):
    p=read(DEST/'protocol.json');_,c,g=setup()
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:
            atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    s,phase=job.split('_');d=DEST/s
    if phase=='fit':collect(s,DEST,1)
    import torch
    from algos.v2_value_policy import fit,networks,Selector
    torch.set_num_threads(1)
    file=OUT/s/'models.pt';assert sha(file)==p['models'][s]
    data=torch.load(file,map_location='cpu',weights_only=False)
    rank=(REF/s if phase=='reward' else d)/'rank.pt'
    if phase=='fit':
        start=time.perf_counter();assert sha(d/'labels.npz')==read(d/'collect.json')['sha256']
        with np.load(d/'labels.npz') as labels:
            with np.load(REF/s/'labels.npz') as prev:
                for k in ('routes','ctx','step','seed','x'):np.testing.assert_array_equal(labels[k],prev[k])
                np.testing.assert_array_equal(labels['y'][:,:,:2],prev['y'])
            y=labels['y'][:,:,2]
            assert np.all(y>=0) and np.all(y==np.floor(y))
            nets,stats,loss=fit(labels,p,int(s),only=['six'],six_target=2)
            # Set a per-generator threshold on training states only, using no test feedback.
            thresholds={};stats['ctx']=data['stats']['ctx']
            for mode in p['modes']:
                nets[mode].load_state_dict(data['weights'][mode]);nets[mode].eval()
                selector=Selector(nets,stats,mode,'six',p['budget'],1)
                gains=[]
                for args in zip(labels['routes'],labels['x'],labels['ctx']):
                    selector(*args);gains.append(selector.advantage)
                thresholds[mode]=float(np.quantile(gains,.8))
        torch.save(dict(weights=nets['six'].state_dict(),x=stats['x']),rank)
        atomic_json(d/'fit.json',dict(sha256=sha(rank),loss=loss,thresholds=thresholds,opportunities=int((y.max(1)>y[:,1]).sum()),seconds=time.perf_counter()-start))
        return
    nets=networks(int(s));h=sha(file)
    if phase in p['scorers']:
        h=sha(rank);assert h==read(rank.parent/'fit.json')['sha256']
        new=torch.load(rank,map_location='cpu',weights_only=False)
        data['weights']['six']=new['weights'];data['stats']['x']=new['x']
    for k,m in nets.items():m.load_state_dict(data['weights'][k]);m.eval()
    for mode in p['modes']:
        name=mode+'_'+phase
        margin=read(d/'fit.json')['thresholds'][mode] if phase=='matched' else p['margins'][phase]
        pol=Selector(nets,data['stats'],mode,'six',p['budget'],1,margin)
        result=evaluate(name,p,c,g,pol)
        for row in result['rows']:row['changed_vs_w0']=row.pop('changed')
        result.update(model_sha256=sha(file),rank_sha256=h,mean_candidates=float(np.mean(pol.sizes)),
                      margin=margin,switches=pol.switches,switch_rate=pol.switches/len(pol.sizes))
        atomic_json(d/(name+'.json'),result)


def launch():
    start=time.perf_counter();p,_,_=setup()
    p.update(version=DEST.name,test=[850000,850100],modes=['mlp','diffusion'],scorers=['reward','matched','half'],
             margins=dict(reward=2.,matched='training q80',half=.5),models={s:read(OUT/s/'fit.json')['sha256'] for s in p['training']},
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Primary: diffusion matched vs strongest rule. Six-step count differences vs reward guard. Secondary: fixed half-task margin. W1 retained in all cases. Each fit >= strongest rule +0.5pp, reward >= rule and crash <=5%.')
    DEST.mkdir(parents=True);atomic_json(DEST/'protocol.json',p)
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err,(DEST/(job+'.log')).open('xb') as log:
            subprocess.run([sys.executable,__file__,job],stderr=err,stdout=log,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        fits=[pool.submit(run,s+'_fit') for s in p['training']]
        jobs=[pool.submit(run,'r'+str(i)) for i in range(4)]
        for s,f in zip(p['training'],fits):
            f.result();jobs.extend(pool.submit(run,s+'_'+k) for k in p['scorers'])
        for f in jobs:f.result()
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    pairs=[(m+'_'+a,m+'_'+b) for m in p['modes'] for a,b in [('matched','reward'),('half','reward')]]
    report(DEST,pairs+[('diffusion_'+k,'mlp_'+k) for k in p['scorers']])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
