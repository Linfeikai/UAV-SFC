"""Offline edit fitting and fixed-budget paired evaluation. CPU only."""
import sys,time,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from scripts.residual_rules import setup,comparison,atomic_json
from scripts.train_queued_whole import evaluate
from algos.queued_residual import edits,network,schedule,ResidualPolicy,state_condition
from algos.queued_whole_tree import WholeTreePolicy


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(p,g,out):
    data=[]; inputs={}; rows=0
    for path in p['training_data']:
        inputs[path]=sha(ROOT/path)
        with np.load(ROOT/path) as d: x,y,o=d['x'],d['y'],d['offsets']
        rows+=len(x)
        for a,b in zip(o[:-1],o[1:]):
            e=edits(x[a:b]); local=np.flatnonzero((e.sum(1)>0)&(e.sum(1)<=2))
            if len(local)==0: continue
            best=y[a+local].max(); choices=local[y[a+local]>=best-.01]
            data.append((state_condition(x[a:a+1],g)[0],2*e[choices]-1,4 if best-y[a]>.2 else 1))
    c=np.stack([d[0] for d in data]); mean=c.mean(0);scale=c.std(0).clip(.01)
    fit=dict(mean=mean,scale=scale); c=torch.from_numpy(np.clip((c-mean)/scale,-10,10))
    w=np.array([d[2] for d in data]); a=schedule(p)
    info=dict(input_hashes=inputs,states=len(c),improvable=int((w==4).sum()),reused_candidate_rows=rows,new_branch_steps=0)
    for mode in ('mlp','diffusion'):
        start=time.perf_counter(); torch.manual_seed(p['training_seed']);rng=np.random.default_rng(p['training_seed'])
        net=network(p); opt=torch.optim.Adam(net.parameters(),lr=.0005); losses=[]
        for i in range(p['updates']):
            ids=rng.choice(len(c),p['batch'],p=w/w.sum())
            y=torch.from_numpy(np.stack([data[j][1][rng.integers(len(data[j][1]))] for j in ids]))
            t=torch.zeros(len(ids),dtype=torch.long);z=torch.zeros_like(y)
            if mode=='diffusion':
                t=torch.randint(len(a),(len(ids),)); z=a[t,None].sqrt()*y+(1-a[t,None]).sqrt()*torch.randn_like(y)
            loss=(net(c[ids],z,t)-y).square().mean();opt.zero_grad();loss.backward();opt.step()
            if (i+1)%100==0: losses.append(loss.item())
        fit[mode]=net.state_dict();info[mode]=dict(seconds=time.perf_counter()-start,loss_every_100=losses,updates=i+1)
        print(mode,info[mode],flush=True)
    torch.save(fit,out/'actors.pt'); info['sha256']=sha(out/'actors.pt');atomic_json(out/'fit.json',info)
    return torch.load(out/'actors.pt',map_location='cpu',weights_only=False)


def main(out):
    start=time.perf_counter();torch.set_num_threads(2);p,cfg,ss,refs=setup()
    assert p==json.loads((out/'benchmark/protocol.json').read_text())
    rules=json.loads((out/'benchmark/rules.json').read_text())['rules']
    assert [m['name'] for m in rules]==p['baselines'] and len(rules)==18
    best=max(rules,key=lambda m:(m['success_rate_pct'],m['mean_episode_reward']))
    assert sha(ROOT/p['teacher_model'])==p['teacher_sha256']
    tree=WholeTreePolicy.load(ROOT/p['teacher_model']);assert tree.margin==.2
    dest=out/'trial';dest.mkdir(exist_ok=False)
    fit=train(p,tree.geometry,dest);metrics={}
    for name in p['methods']:
        pol=ResidualPolicy(name,tree,p,fit); m=evaluate(pol,cfg,ss,refs);m['name']=name
        m.update(mean_candidates=float(np.mean(pol.scored)),edits=np.bincount(pol.changes).tolist())
        m['vs_rule']=comparison(m,best)
        m['gate']=bool(m['vs_rule']['completion_gain_pp']>=.5 and m['crash_episode_rate_pct']<=5 and m['vs_rule']['mean_episode_reward_gain']>=0)
        metrics[name]=m;atomic_json(dest/(name+'.json'),m)
        print(name,m['success_rate_pct'],m['vs_rule'],flush=True)
    for m in rules+list(metrics.values()):
        assert [r['seed'] for r in m['episodes']]==ss
        for r,b in zip(m['episodes'],best['episodes']):
            assert r['arrivals_sha256']==b['arrivals_sha256']
            assert sum(r[k] for k in ('completed','timeout','dropped','crash_failed'))==r['full_horizon_available']
    comparisons={k:comparison(metrics['diffusion'],metrics[k]) for k in ['nearest','random','mlp']}
    report=dict(run_id=out.name,source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        seconds_excluding_rules=time.perf_counter()-start,paired_checks=True,comparisons=comparisons,
        diffusion_advantage=all(v['paired_episode_bootstrap95_pp'][0]>0 for v in comparisons.values()),
        results={m['name']:{k:v for k,v in m.items() if k not in ('episodes','totals')} for m in [best,*metrics.values()]})
    atomic_json(dest/'summary.json',report)

if __name__=='__main__':
    with threadpool_limits(limits=2): main(Path(sys.argv[1]))
