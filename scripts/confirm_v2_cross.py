"""Independent frozen-policy confirmation for MLP/diffusion with the 900-step gate."""
import json,sys,time,subprocess,concurrent.futures
from pathlib import Path
import numpy as np
import run_v2_cross as cross

DEST=Path('experiments/research_20261218/v2_cross_confirm_v2')
SRC=cross.SRC

def launch():
    start=time.perf_counter();p=cross.read(cross.DEST/'protocol.json')
    p.update(version=DEST.name,test=[868000,868100],modes=['diffusion_new','mlp_new'],
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Frozen cross-cohort confirmation. No fit/tuning. Compare dedicated diffusion/MLP proposal networks using the same frozen 900-update gate against W1 on new seeds 868000-868099.')
    DEST.mkdir(parents=True);cross.atomic_json(DEST/'protocol.json',p)
    for s in p['training']:(DEST/s).mkdir()
    def run(job):
        code="import sys; sys.path.insert(0, 'scripts'); from pathlib import Path; import run_v2_cross as c; c.DEST=Path(sys.argv[1]); c.worker(sys.argv[2])"
        with (DEST/(job+'.stderr')).open('xb') as err:
            subprocess.run([sys.executable,'-c',code,str(DEST),job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    jobs=['r'+str(i) for i in range(4)]+[f'{s}_{m}' for s in p['training'] for m in p['modes']]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run,j) for j in jobs]):f.result()
    cross.atomic_json(DEST/'elapsed.json',{'seconds':time.perf_counter()-start})
    summarize(p)

def summarize(p):
    ref=cross.read(DEST/'w1.json');den=np.array([r['arrivals'] for r in ref['rows']]);n=len(den)
    data={};counts={m:[] for m in p['modes']}
    for s in p['training']:
        data[s]={}
        for m in p['modes']:
            result=cross.read(DEST/s/(m+'.json'))
            assert [r['sha'] for r in result['rows']]==[r['sha'] for r in ref['rows']]
            assert [r['seed'] for r in result['rows']]==list(range(*p['test']))
            data[s][m]=result;counts[m].append([r['completed'] for r in result['rows']])
    idx=np.random.default_rng(771024).integers(n,size=(10000,n));base=np.array([r['completed'] for r in ref['rows']])
    pairs={}
    for m in p['modes']:
        a=np.array(counts[m]);d=a-np.tile(base,(len(p['training']),1))
        reps=100*d[:,idx].sum(axis=2).sum(axis=0)/(len(p['training'])*den[idx].sum(axis=1))
        pairs[m+' vs w1']={'pp':float(100*d.sum()/(len(p['training'])*den.sum())),
                           'ci95':[float(v) for v in np.quantile(reps,[.025,.975])],
                           'tasks_by_seed':d.sum(axis=1).astype(int).tolist()}
    means={m:{k:float(np.mean([data[s][m][k] for s in p['training']])) for k in ['rate','reward','energy','latency','steps','crash','mean_candidates']} for m in p['modes']}
    per_seed={s:{m:{k:float(data[s][m][k]) for k in ['rate','reward','energy','latency','steps','crash']} for m in p['modes']} for s in p['training']}
    out={'baseline':{k:float(ref[k]) for k in ['rate','reward','energy','latency','steps','crash']},'means':means,'per_seed':per_seed,'pairs':pairs,'checks':True,
         'bootstrap':{'seed':771024,'replicates':10000,'paired_resample':'100 test episodes; average across three fixed training seeds'}}
    cross.atomic_json(DEST/'summary.json',out)
    print(json.dumps(out,indent=2))

if __name__=='__main__':launch()


