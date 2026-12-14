"""Fixed pilot weights; swap only the retained default route on new seeds."""
from v2_value import OUT,setup,sha,evaluate,atomic_json,json,np,time,subprocess,sys,concurrent
from report_v2_value import report,read
from algos.v2_value_policy import networks,Selector
import torch

DEST=OUT.parent/'v2_value_anchor_v1'


def worker(job):
    _,c,g=setup();p=read(DEST/'protocol.json');torch.set_num_threads(1)
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:
            atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    s,scorer=job.split('_');file=OUT/s/'models.pt'
    assert sha(file)==p['models'][s]
    nets=networks(int(s));data=torch.load(file,weights_only=False,map_location='cpu')
    for k,m in nets.items():m.load_state_dict(data['weights'][k]);m.eval()
    for mode in p['modes']:
        anchor=int(mode.endswith('1'));name=mode+'_'+scorer
        pol=Selector(nets,data['stats'],mode.rstrip('1'),scorer,p['budget'],anchor)
        result=evaluate(name,p,c,g,pol)
        result.update(mean_candidates=float(np.mean(pol.sizes)),model_sha256=sha(file),anchor=anchor)
        atomic_json(DEST/s/(name+'.json'),result)


def launch():
    start=time.perf_counter();p=read(OUT/'protocol.json')
    assert read(OUT/'summary.json')['best']=='w1'
    p.update(version=DEST.name,test=[846000,846100],modes=['mlp','diffusion','mlp1','diffusion1'],
             models={s:read(OUT/s/'fit.json')['sha256'] for s in p['training']},
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             primary='Compare six-slot diffusion with W1 default vs strongest rule and vs original default. Reuse weights and .05 margin; no tuning. Suffix 1 = W1 default.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:(DEST/s).mkdir()
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
    jobs=[s+'_'+k for s in p['training'] for k in p['scorers']]+['r0','r1','r2','r3']
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(run,jobs))
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start));report(DEST)

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
