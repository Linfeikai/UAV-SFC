"""Matched W0 vs W1 training distribution, fixed generators and W1 default."""
from v2_value import OUT,setup,sha,collect,evaluate,atomic_json,np,time,subprocess,sys,concurrent
from report_v2_value import read,report

DEST=OUT.parent/'v2_w1_rank_v1'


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
    rank=d/'rank.pt'
    if phase=='fit':
        start=time.perf_counter();assert sha(d/'labels.npz')==read(d/'collect.json')['sha256']
        with np.load(d/'labels.npz') as labels:
            nets,stats,loss=fit(labels,p,int(s),only=['six'])
        torch.save(dict(weights=nets['six'].state_dict(),x=stats['x']),rank)
        atomic_json(d/'fit.json',dict(sha256=sha(rank),loss=loss,seconds=time.perf_counter()-start))
        return
    nets=networks(int(s));h=sha(file)
    if phase!='old':
        h=sha(rank);assert h==read(d/'fit.json')['sha256']
        new=torch.load(rank,map_location='cpu',weights_only=False)
        data['weights']['six']=new['weights'];data['stats']['x']=new['x']
    for k,m in nets.items():m.load_state_dict(data['weights'][k]);m.eval()
    for mode in p['modes']:
        name=mode+'_'+phase
        pol=Selector(nets,data['stats'],mode,'six',p['budget'],1,p['margins'][phase])
        result=evaluate(name,p,c,g,pol)
        for row in result['rows']:row['changed_vs_w0']=row.pop('changed')
        result.update(model_sha256=sha(file),rank_sha256=h,mean_candidates=float(np.mean(pol.sizes)),
                      switches=pol.switches,switch_rate=pol.switches/len(pol.sizes))
        atomic_json(d/(name+'.json'),result)


def launch():
    start=time.perf_counter();p,_,_=setup()
    p.update(version=DEST.name,test=[848000,848050],modes=['mlp','diffusion'],scorers=['old','new','guard'],
             margins=dict(old=.05,new=.05,guard=2.),models={s:read(OUT/s/'fit.json')['sha256'] for s in p['training']},
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Six-step ranker only. Old W0 vs new W1 roll-in and continuation, same seeds. Guard requires predicted advantage >2. W1 retained in all cases. Each fit >= strongest rule +0.5pp, reward >= rule and crash <=5%.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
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
    pairs=[(m+'_'+a,m+'_'+b) for m in p['modes'] for a,b in [('new','old'),('guard','new')]]
    report(DEST,pairs+[('diffusion_'+k,'mlp_'+k) for k in p['scorers']])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
