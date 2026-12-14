"""Run independent R4 fits and score all three seeds on one unused cohort."""
from pathlib import Path
import concurrent.futures, json, subprocess, sys, time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.tri_rules import ROOT, atomic_json, load_protocol, arrival_reference, run_policy

OUT=ROOT/'experiments/research_20261214/tri_r4_replicas_v1'
BASE=OUT.parent/'tri_r4_v1'

def read(path):
    return json.loads(path.read_text())

def worker(job):
    start=time.perf_counter()
    p,c=load_protocol(OUT/'protocol.json')
    ss=list(range(p['test'][0],p['test'][1]+1))
    if job.startswith('rule'):
        refs={s:arrival_reference(c,s) for s in ss}
        for name in p['baselines'][int(job[-1])::4]:
            atomic_json(OUT/(name+'.json'),run_policy(c,0.,name,ss,refs))
    else:
        import torch, numpy as np
        from scripts.tri_collect import collect
        from scripts.tri_pilot import train,evaluate,geometry_from_config
        from scripts.r4_gate import load_fit,sha
        from algos.r4_policy import R4Policy
        seed=int(job); dest=OUT/job; dest.mkdir()
        if seed!=42:
            torch.set_num_threads(2)
            cfg=read(OUT/'protocol.json');cfg.update(seed=seed,train=cfg['training'][job],status='open')
            atomic_json(dest/'protocol.json',cfg)
            collect(dest/'protocol.json',dest); (dest/'fit').mkdir()
            train(cfg,dest/'fit',dest)
        fit=(BASE if seed==42 else dest)/'fit'
        if seed==42: assert sha(fit/'models.pt')==p['frozen42']
        torch.set_num_threads(1); models,stats=load_fit(fit)
        refs={s:arrival_reference(c,s) for s in ss}
        for name in p['methods']:
            pol=R4Policy(geometry_from_config(c),p,name,models,stats,{})
            m=evaluate(pol,c,ss,refs);m.update(name=name,training_seed=seed,edits=np.bincount(pol.changed).tolist(),model_sha256=sha(fit/'models.pt'))
            atomic_json(dest/(name+'.json'),m)
    atomic_json(OUT/(job+'_time.json'),dict(seconds=time.perf_counter()-start))

def launch():
    start=time.perf_counter(); p=read(BASE/'protocol.json')
    assert p['env_config']==read(ROOT/'conf/scenarios/tri_queue_v1.json')['env_config']
    for k in ['train','gate_train','confirmation','seed']: del p[k]
    p.update(version=OUT.name,training={'43':[835000,835015],'44':[836000,836015]},test=[837000,837099],
        frozen42='528615d55bab586f76f2127806dfdf0c2a68c11721fd011ea8b40675502b166f',methods=['diffusion','mlp','nearest','random'],
        decision='Each diffusion fit must beat best of 18 rules by >=0.5 pp, reward >= best and crash <=5%. Compare matched MLP, nearest and random separately by paired episode bootstrap. No selection or tuning.',
        source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    OUT.mkdir();atomic_json(OUT/'protocol.json',p)
    def run(job):
        with (OUT/(job+'.log')).open('xb') as log,(OUT/(job+'.stderr')).open('xb') as err:
            subprocess.run([sys.executable,'-u',__file__,job],check=True,stdout=log,stderr=err)
    with concurrent.futures.ThreadPoolExecutor(7) as pool:
        list(pool.map(run,['43','44','42','rule0','rule1','rule2','rule3']))
    atomic_json(OUT/'elapsed.json',dict(seconds=time.perf_counter()-start))

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
