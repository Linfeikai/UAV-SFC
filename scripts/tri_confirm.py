"""Independent, frozen three-aircraft replication. No refitting or tuning."""
import sys,time,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from scripts.tri_rules import OUT,load_protocol,arrival_reference,run_policy,atomic_json
from scripts.train_queued_whole import evaluate,comparison
from algos.hotspot_shared_motion import geometry_from_config
from algos.tri_policy import TriPolicy,nets


def main(phase):
    torch.set_num_threads(1);start=time.perf_counter()
    p,c=load_protocol(OUT/'protocol.json');g=geometry_from_config(c)
    f=OUT/'trial/models.pt';assert hashlib.sha256(f.read_bytes()).hexdigest()=='d9c2f5de1dd59999f81cc129b4dfb67b6cdc87ae4d83375bea7bf8a5de9c6fa7'
    dest=OUT/phase;dest.mkdir(exist_ok=False);ss=list(range(823000,823100));refs={s:arrival_reference(c,s) for s in ss}
    fit=torch.load(f,map_location='cpu',weights_only=False);stats=fit['stats'];models=nets(len(stats['c'][0]),len(stats['x'][0]))
    for k,m in models.items():m.load_state_dict(fit['weights'][k]);m.eval()
    groups={'rules_a':p['baselines'][::2],'rules_b':p['baselines'][1::2],'learned_a':['diffusion','nearest'],'learned_b':['mlp','random','all_local']}
    for name in groups[phase]:
        if name in p['baselines']:m=run_policy(c,0.,name,ss,refs)
        else:
            pol=TriPolicy(g,p,name,models,stats);m=evaluate(pol,c,ss,refs);m.update(name=name,mean_scored=float(np.mean(pol.scored)),edits=np.bincount(pol.changed).tolist())
        atomic_json(dest/(name+'.json'),m);print(name,m['success_rate_pct'],flush=True)
    atomic_json(dest/'elapsed.json',dict(seconds=time.perf_counter()-start))


def report():
    p,_=load_protocol(OUT/'protocol.json');ms={}
    for group in ['rules_a','rules_b','learned_a','learned_b']:
        for path in (OUT/group).glob('*.json'):
            if path.stem!='elapsed':ms[path.stem]=json.loads(path.read_text())
    assert set(ms)==set(p['methods']+p['baselines'])
    best=max([ms[k] for k in p['baselines']],key=lambda m:(m['success_rate_pct'],m['mean_episode_reward']))
    for k,m in ms.items():
        assert [e['seed'] for e in m['episodes']]==list(range(823000,823100))
        for r,b in zip(m['episodes'],best['episodes']):
            assert r['arrivals_sha256']==b['arrivals_sha256']
            assert sum(r[key] for key in ('completed','timeout','dropped','crash_failed'))==r['full_horizon_available']
        if k in p['methods']:
            v=comparison(m,best);m['vs_best']=v;m['gate']=v['completion_gain_pp']>=.5 and v['mean_episode_reward_gain']>=0 and m['crash_episode_rate_pct']<=5
            print(k,v,m['gate'])
    pairs={k:comparison(ms['diffusion'],ms[k]) for k in ['nearest','random','mlp']};print(pairs)
    atomic_json(OUT/'confirmation.json',dict(best=best['name'],pairs=pairs,paired_checks=True,results={k:{i:v for i,v in m.items() if i!='episodes'} for k,m in ms.items()}))

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:main(sys.argv[1])
