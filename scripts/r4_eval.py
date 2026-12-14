"""Matched R4 pilot and conditional confirmation. Fixed models, no test fitting."""
from pathlib import Path
import sys,json,time,concurrent.futures,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from scripts.r4_prepare import setup,OUT,atomic_json,ROOT
from scripts.r4_gate import load_fit,sha,veto_net,geometry_from_config
from scripts.tri_pilot import evaluate,comparison,TriPolicy
from algos.r4_policy import R4Policy


def worker(phase,part):
    start=time.perf_counter();torch.set_num_threads(1);p,c,ss,refs=setup(phase);g=geometry_from_config(c)
    models,stats=load_fit(OUT/'fit');gf=OUT/'gate/gates.pt'
    assert sha(gf)==json.loads((OUT/'gate/cost.json').read_text())['sha256']
    data=torch.load(gf,map_location='cpu',weights_only=False);gates={}
    for key,w in data['weights'].items():
        net=veto_net(data['width']);net.load_state_dict(w);gates[key]=net.eval()
    for name in p['methods'][part::3]:
        if name=='old_r0_diffusion':
            prev=OUT.parent/'tri_queue_v1/trial';assert sha(prev/'models.pt')=='d9c2f5de1dd59999f81cc129b4dfb67b6cdc87ae4d83375bea7bf8a5de9c6fa7'
            pol=TriPolicy(g,p,'diffusion',*load_fit(prev))
        else:pol=R4Policy(g,p,name,models,stats,gates)
        m=evaluate(pol,c,ss,refs);m.update(name=name,edits=np.bincount(pol.changed).tolist(),vetoes=getattr(pol,'vetoes',0),mean_scored=float(np.mean(pol.scored)))
        atomic_json(OUT/phase/(name+'.json'),m);print(name,m['success_rate_pct'],flush=True)
    atomic_json(OUT/phase/f'elapsed{part}.json',dict(seconds=time.perf_counter()-start))


def report(phase):
    dest=OUT/phase;p=json.loads((OUT/'protocol.json').read_text());ss=list(range(p[phase][0],p[phase][1]+1))
    rules=sum([json.loads((dest/(k+'.json')).read_text())['rules'] for k in ('a','b')],[])
    assert sorted(r['name'] for r in rules)==sorted(p['baselines'])
    best=max(rules,key=lambda m:(m['success_rate_pct'],m['mean_episode_reward']))
    ms={m['name']:m for m in rules}
    for k in p['methods']:
        m=json.loads((dest/(k+'.json')).read_text());ms[k]=m;v=comparison(m,best)
        m.update(vs_best=v,gate=v['completion_gain_pp']>=.5 and v['mean_episode_reward_gain']>=0 and m['crash_episode_rate_pct']<=5)
    for m in ms.values():
        assert [r['seed'] for r in m['episodes']]==ss
        for r,b in zip(m['episodes'],best['episodes']):
            assert r['arrivals_sha256']==b['arrivals_sha256']
            assert sum(r[k] for k in ('completed','timeout','dropped','crash_failed'))==r['full_horizon_available']
    pairs={}
    for suffix in ('','_keep','_three'):
        pairs['diffusion'+suffix]={k:comparison(ms['diffusion'+suffix],ms[k]) for k in set(['mlp'+suffix,'nearest','random','diffusion','old_r0_diffusion'])}
    passed=[k for k in p['methods'] if k!='old_r0_diffusion' and ms[k]['gate']]
    atomic_json(dest/'summary.json',dict(phase=phase,best=best['name'],checks=True,paired=pairs,passed=passed,advance=bool(passed),
        results={k:{key:v for key,v in m.items() if key!='episodes'} for k,m in ms.items()}))
    print(best['name'],best['success_rate_pct'],passed)

if __name__=='__main__':
    phase=sys.argv[1];dest=OUT/phase
    if len(sys.argv)==3:worker(phase,int(sys.argv[2]))
    else:
        def launch(i):
            with (dest/f'worker{i}.stderr.log').open('xb') as err:
                subprocess.run([sys.executable,'-u',__file__,phase,str(i)],check=True,stderr=err)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(launch,range(3)))
        report(phase)
