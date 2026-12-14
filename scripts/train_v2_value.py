from v2_value import OUT,setup,sha,evaluate,atomic_json,json,np,time,subprocess,sys,concurrent
import torch
from algos.v2_value_policy import fit,networks,Selector


def worker(job):
    torch.set_num_threads(1);p,c,g=setup();seed,phase=job.split('_');dest=OUT/seed;file=dest/'models.pt'
    if phase=='train':
        start=time.perf_counter();path=dest/'labels.npz'
        assert sha(path)==json.loads((dest/'collect.json').read_text())['sha256']
        with np.load(path) as data:
            assert set(data['seed'])==set(range(*p['training'][seed])) and not set(data['seed']).intersection(range(*p['test']))
            nets,stats,losses=fit(data,p,int(seed))
        with file.open('xb') as f:torch.save(dict(weights={k:m.state_dict() for k,m in nets.items()},stats=stats),f)
        atomic_json(dest/'fit.json',dict(seconds=time.perf_counter()-start,losses=losses,sha256=sha(file)))
        return
    assert sha(file)==json.loads((dest/'fit.json').read_text())['sha256']
    data=torch.load(file,weights_only=False,map_location='cpu');nets=networks(int(seed))
    for k,m in nets.items():m.load_state_dict(data['weights'][k]);m.eval()
    for mode in p['modes']:
        name=mode+'_'+phase
        policy=Selector(nets,data['stats'],mode,phase,p['budget'])
        result=evaluate(name,p,c,g,policy)
        result.update(mean_candidates=float(np.mean(policy.sizes)),model_sha256=sha(file))
        atomic_json(dest/(name+'.json'),result)


def launch():
    start=time.perf_counter();p,_,_=setup()
    with (OUT/'training.json').open('x') as f:json.dump(dict(source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),margin=.05),f)
    def run(job):
        with (OUT/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(run,[s+'_train' for s in p['training']]))
        list(pool.map(run,[s+'_'+k for s in p['training'] for k in p['scorers']]))
    atomic_json(OUT/'elapsed.json',dict(seconds=time.perf_counter()-start))

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
