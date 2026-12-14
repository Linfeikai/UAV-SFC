"""Validate task pairing, aggregate across frozen fits, resample by episode."""
from r4_rank import OUT, PREV, read, atomic_json
from scripts.screen_queued_scenario import comparison
from scripts.r4_gate import sha
import numpy as np


def main():
    p=read(OUT/'protocol.json');q=read(PREV/'protocol.json')
    assert all(p[k]==q[k] for k in ['env_config','margin','anchor','budget','baselines','updates'])
    assert not any(f.stat().st_size for f in OUT.glob('*.stderr'))
    rules=[read(OUT/(name+'.json')) for name in p['baselines']]
    assert len(rules)==18 and [m['name'] for m in rules]==p['baselines']
    best=max(rules,key=lambda m:(m['success_rate_pct'],m['mean_episode_reward']))
    ss=list(range(p['test'][0],p['test'][1]+1))
    den=np.array([e['full_horizon_available'] for e in best['episodes']])
    def checked(m):
        assert [e['seed'] for e in m['episodes']]==ss
        for e,b in zip(m['episodes'],best['episodes']):
            assert e['arrivals_sha256']==b['arrivals_sha256']
            assert sum(e[k] for k in ('completed','timeout','dropped','crash_failed'))==e['full_horizon_available']==b['full_horizon_available']
        assert abs(100*sum(e['completed'] for e in m['episodes'])/den.sum()-m['success_rate_pct'])<1e-8
        return {k:v for k,v in m.items() if k!='episodes'}
    results={};counts={};fits={}
    for seed in p['sources']:
        dest=OUT/seed;fit=read(dest/'fit.json');fits[seed]=fit
        assert fit['sha256']==sha(dest/'rank.pt') and fit['seed']==int(seed)
        results[seed]={}
        for name in p['methods']:
            m=read(dest/(name+'.json'))
            assert m['name']==name and m['seed']==int(seed) and m['mean_scored']<=9 and not m['inference_uses_simulator']
            v=comparison(m,best)
            passed=v['completion_gain_pp']>=.5 and v['mean_episode_reward_gain']>=0 and m['crash_episode_rate_pct']<=5
            results[seed][name]=dict(checked(m),vs_best=v,passed=passed)
            counts.setdefault(name,[]).append([e['completed'] for e in m['episodes']])
    fields=['success_rate_pct','mean_episode_reward','crash_episode_rate_pct','energy_j_per_executed_step','mean_episode_steps','mean_completed_latency_s','mean_scored']
    means={k:{f:float(np.mean([r[k][f] for r in results.values()])) for f in fields} for k in counts}
    idx=np.random.default_rng(772121).integers(0,len(ss),(4000,len(ss)))
    contrasts={}
    for a,b in [('rank_'+m,'base_'+m) for m in ('mlp','diffusion','diverse')]+[(s+'_'+m,s+'_'+n) for s in ('base','rank') for m,n in [('diverse','diffusion'),('diffusion','mlp'),('diverse','mlp')]]+[('rank_diverse','base_diffusion')]:
        diff=np.array(counts[a])-np.array(counts[b]);d=diff.mean(0)
        contrasts[a+' vs '+b]=dict(by_seed_pp=(100*diff.sum(1)/den.sum()).tolist(),mean_pp=float(100*d.sum()/den.sum()),ci95=np.quantile(100*d[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist())
    report=dict(run=OUT.name,source=p['source'],seconds=read(OUT/'elapsed.json')['seconds'],checks=True,arrivals=int(den.sum()),best=best['name'],rules={m['name']:checked(m) for m in rules},fits=fits,results=results,means=means,contrasts=contrasts)
    atomic_json(OUT/'summary.json',report)
    print(report['seconds'],report['arrivals'],best['name'],[best[f] for f in fields[:-1]])
    for k,m in means.items():print(k,[round(r[k]['success_rate_pct'],3) for r in results.values()],[round(f,4) for f in m.values()],all(r[k]['passed'] for r in results.values()))
    for k,m in contrasts.items():print(k,round(m['mean_pp'],4),np.round(m['ci95'],4))

if __name__=='__main__':main()
