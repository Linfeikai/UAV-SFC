"""Check matched tasks and summarize the predeclared replication, without refitting."""
from r4_replicate import OUT,BASE,read,atomic_json
from scripts.screen_queued_scenario import comparison
import hashlib,numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=read(OUT/'protocol.json'); original=read(BASE/'protocol.json')
    for k in ('env_config','anchor','labels_per_state','budget','updates','margin','baselines'):
        assert p[k]==original[k]
    assert not any(f.stat().st_size for f in OUT.glob('*.stderr'))
    rules=[read(OUT/(k+'.json')) for k in p['baselines']]
    assert [m['name'] for m in rules]==p['baselines'] and len(rules)==18
    best=max(rules,key=lambda m:(m['success_rate_pct'],m['mean_episode_reward']))
    seeds=list(range(p['test'][0],p['test'][1]+1))
    def check(m):
        assert [e['seed'] for e in m['episodes']]==seeds
        for e,b in zip(m['episodes'],best['episodes']):
            assert e['arrivals_sha256']==b['arrivals_sha256']
            assert sum(e[k] for k in ('completed','timeout','dropped','crash_failed'))==e['full_horizon_available']==b['full_horizon_available']
        assert abs(m['success_rate_pct']-100*sum(e['completed'] for e in m['episodes'])/sum(e['full_horizon_available'] for e in m['episodes']))<1e-8
        return {k:v for k,v in m.items() if k!='episodes'}
    results={};differences=[]
    for seed in ('42','43','44'):
        dest=OUT/seed;root=BASE if seed=='42' else dest
        cfg=read(root/'protocol.json');fit=read(root/'fit/fit.json')
        assert cfg['seed']==int(seed) and cfg['train']==p['training'].get(seed,original['train'])
        assert digest(root/'data/labels.npz')==fit['labels_sha256']
        assert digest(root/'fit/models.pt')==fit['model_sha256']
        ms={k:read(dest/(k+'.json')) for k in p['methods']}
        assert all(m['training_seed']==int(seed) and m['model_sha256']==fit['model_sha256'] for m in ms.values())
        d=ms['diffusion'];v=comparison(d,best)
        passed=v['completion_gain_pp']>=.5 and v['mean_episode_reward_gain']>=0 and d['crash_episode_rate_pct']<=5
        pairs={k:comparison(d,m) for k,m in ms.items() if k!='diffusion'}
        differences.append([e['completed']-b['completed'] for e,b in zip(d['episodes'],ms['mlp']['episodes'])])
        results[seed]=dict(train=cfg['train'],fit=fit,cost=read(root/'data/cost.json'),vs_best=v,passed=passed,pairs=pairs,methods={k:check(m) for k,m in ms.items()})
    for key in ['labels_sha256','model_sha256']:assert len({r['fit'][key] for r in results.values()})==3
    # Resample matching episodes together across all three fixed fits.
    delta=np.mean(differences,axis=0);den=np.array([e['full_horizon_available'] for e in best['episodes']]);idx=np.random.default_rng(772121).integers(0,len(seeds),(4000,len(seeds)))
    pooled=dict(mean_pp=100*delta.sum()/den.sum(),conditional_ci95=np.quantile(100*delta[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist())
    summary=dict(source=p['source'],run_id=OUT.name,elapsed=read(OUT/'elapsed.json'),best=best['name'],rules={m['name']:check(m) for m in rules},results=results,vs_mlp=pooled,all_passed=all(r['passed'] for r in results.values()),checks=True)
    atomic_json(OUT/'summary.json',summary)
    print(best['name'],pooled,summary['all_passed'])

if __name__=='__main__':main()
