"""Fixed-protocol CPU pilot for the three-aircraft queued service setting."""
import sys,time,json,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from scripts.tri_rules import OUT,PROTO,setup,atomic_json
from scripts.train_queued_whole import evaluate,comparison
from algos.hotspot_shared_motion import geometry_from_config
from algos.tri_policy import nets,inputs,normalize,schedule,TriPolicy


def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()


def train(p,dest,OUT=OUT):
    path=OUT/'data/labels.npz'
    with np.load(path) as data:x,e,c,y,o=[data[k] for k in ['x','e','c','y','o']]
    base=np.repeat(o[:-1],np.diff(o));x=inputs(x,x[base]);delta=torch.from_numpy(y-y[base])
    stats={k:(v.mean(0),v.std(0).clip(.01)) for k,v in [('c',c),('x',x)]}
    c=normalize(c,stats['c']);x=normalize(x,stats['x']);a=schedule()
    torch.manual_seed(p['seed']); models=nets(c.shape[1],x.shape[1]);models['diffusion'].load_state_dict(models['mlp'].state_dict())
    groups=[];weights=[];states=[]
    for j,(l,h) in enumerate(zip(o[:-1],o[1:])):
        if h-l<=1:continue
        best=y[l+1:h].max();states.append(j);weights.append(4 if best-y[l]>.2 else 1)
        groups.append(l+1+np.flatnonzero(y[l+1:h]>=best-.01))
    history=dict(labels_sha256=sha(path),states=len(states),improvable=weights.count(4))
    for mode,model in models.items():
        start=time.perf_counter();opt=torch.optim.Adam(model.parameters(),lr=.0007);rng=np.random.default_rng(p['seed']);losses=[]
        for step in range(p['updates']):
            if mode=='critic':
                ids=rng.integers(len(x),size=256);pred=model(x[ids]).flatten();target=delta[ids]
            else:
                js=rng.choice(len(states),128,p=np.array(weights)/sum(weights));ids=[rng.choice(groups[j]) for j in js]
                target=torch.from_numpy(2*e[ids]-1);t=torch.zeros(128,dtype=torch.long);z=torch.zeros_like(target)
                if mode=='diffusion':
                    t=torch.randint(len(a),(128,));z=a[t,None].sqrt()*target+(1-a[t,None]).sqrt()*torch.randn_like(target)
                pred=model(c[np.asarray(states)[js]],z,t)
            loss=(pred-target).square().mean();opt.zero_grad();loss.backward();opt.step()
            if (step+1)%100==0:losses.append(float(loss.detach()))
        history[mode]=dict(updates=step+1,loss=losses,seconds=time.perf_counter()-start);print(mode,losses[-1],flush=True)
    f=dest/'models.pt'; torch.save(dict(stats=stats,weights={k:v.state_dict() for k,v in models.items()}),f)
    history['model_sha256']=sha(f);atomic_json(dest/'fit.json',history)
    fit=torch.load(f,map_location='cpu',weights_only=False); fresh=nets(c.shape[1],x.shape[1])
    for k,m in fresh.items():m.load_state_dict(fit['weights'][k]);m.eval()
    return fresh,fit['stats']


def main():
    torch.set_num_threads(2);start=time.perf_counter();p,c,ss,refs=setup();g=geometry_from_config(c)
    assert PROTO.read_bytes()==(OUT/'protocol.json').read_bytes()
    rules=json.loads((OUT/'rules.json').read_text())['rules'];assert [m['name'] for m in rules]==p['baselines']
    best=max(rules,key=lambda m:(m['success_rate_pct'],m['mean_episode_reward']))
    dest=OUT/'trial';dest.mkdir(exist_ok=False);models,stats=train(p,dest);results={}
    for name in p['methods']:
        policy=TriPolicy(g,p,name,models,stats);m=evaluate(policy,c,ss,refs);m['name']=name
        m.update(edits=np.bincount(policy.changed).tolist(),mean_scored=float(np.mean(policy.scored)))
        m['vs_best']=comparison(m,best);m['gate']=m['vs_best']['completion_gain_pp']>=.5 and m['vs_best']['mean_episode_reward_gain']>=0 and m['crash_episode_rate_pct']<=5
        results[name]=m;atomic_json(dest/(name+'.json'),m);print(name,m['success_rate_pct'],m['vs_best'],flush=True)
    for m in rules+list(results.values()):
        assert [r['seed'] for r in m['episodes']]==ss
        for r,b in zip(m['episodes'],best['episodes']):
            assert r['arrivals_sha256']==b['arrivals_sha256']
            assert sum(r[k] for k in ('completed','timeout','dropped','crash_failed'))==r['full_horizon_available']
    pairs={k:comparison(results['diffusion'],results[k]) for k in ('nearest','random','mlp')}
    summary=dict(run_id=OUT.name,source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        seconds=time.perf_counter()-start,paired_checks=True,pairs=pairs,
        diffusion_advantage=all(m['paired_episode_bootstrap95_pp'][0]>0 for m in pairs.values()),
        results={m['name']:{k:v for k,v in m.items() if k!='episodes'} for m in [best,rules[8],*results.values()]})
    atomic_json(dest/'summary.json',summary)

if __name__=='__main__':main()
