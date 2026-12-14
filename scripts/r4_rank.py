"""Frozen R4 generators: within-state ranking x proposal diversity CPU ablation."""
from pathlib import Path
import sys, subprocess, time, concurrent.futures
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.r4_replicate import OUT as PREV, BASE, read, atomic_json, load_protocol, arrival_reference, run_policy

PILOT=PREV.parent/'tri_rank_v1'
CONFIRM='--confirm' in sys.argv
OUT=PREV.parent/'tri_rank_confirm_v1' if CONFIRM else PILOT


def fit_rank(root, dest, seed, stats, p):
    import torch, numpy as np
    from algos.tri_policy import nets, inputs, normalize
    from scripts.r4_gate import sha
    start=time.perf_counter()
    path=root/'data/labels.npz'
    assert sha(path)==p['sources'][seed]['labels_sha256']
    with np.load(path) as data:
        x,y,o=[data[k] for k in ('x','y','o')]
    base=np.repeat(o[:-1],np.diff(o))
    x=normalize(inputs(x,x[base]),stats['x']); y=torch.from_numpy(y)
    torch.manual_seed(int(seed)); rng=np.random.default_rng(int(seed))
    net=nets(len(stats['c'][0]),x.shape[1])['critic']
    opt=torch.optim.Adam(net.parameters(),lr=.0007)
    # Sample 32 states, eight candidates each (including the base), all 28 pairs.
    valid=np.flatnonzero(np.diff(o)>1)
    a,b=torch.triu_indices(8,8,offset=1)
    for _ in range(p['updates']):
        j=rng.choice(valid,32); lo=o[j,None]
        ids=np.concatenate((lo,rng.integers(lo+1,o[j+1,None],size=(32,7))),axis=1)
        pred=net(x[ids]).squeeze(-1); target=y[ids]
        delta=target[:,a]-target[:,b]; diff=pred[:,a]-pred[:,b]
        # Keep reward units for the original .2 threshold; rank clear wins only.
        rank=torch.nn.functional.softplus(-delta.sign()*diff)
        loss=(diff-delta).square().mean()+((delta.abs()>.2)*rank).mean()
        opt.zero_grad();loss.backward();opt.step()
    file=dest/'rank.pt';torch.save(net.state_dict(),file)
    atomic_json(dest/'fit.json',dict(seed=int(seed),seconds=time.perf_counter()-start,sha256=sha(file),loss=float(loss.detach())))
    return net.eval()


def worker(job):
    p,c=load_protocol(OUT/'protocol.json'); ss=list(range(p['test'][0],p['test'][1]+1))
    refs={s:arrival_reference(c,s) for s in ss}
    if job.startswith('rule'):
        for k in p['baselines'][int(job[-1])::4]:
            atomic_json(OUT/(k+'.json'),run_policy(c,0.,k,ss,refs))
        return
    import torch,numpy as np
    from scripts.r4_gate import sha,load_fit,geometry_from_config
    from scripts.tri_pilot import evaluate
    from algos.r4_policy import R4Policy
    torch.set_num_threads(1); dest=OUT/job;dest.mkdir()
    root=BASE if job=='42' else PREV/job
    assert sha(root/'fit/models.pt')==p['sources'][job]['model_sha256']
    models,stats=load_fit(root/'fit')
    if CONFIRM:
        import copy,shutil
        fit=p['frozen_ranks'][job]
        shutil.copyfile(PILOT/job/'rank.pt',dest/'rank.pt')
        assert sha(dest/'rank.pt')==fit['sha256']
        rank=copy.deepcopy(models['critic'])
        rank.load_state_dict(torch.load(dest/'rank.pt',map_location='cpu',weights_only=True))
        atomic_json(dest/'fit.json',dict(fit,reused=True))
    else:
        rank=fit_rank(root,dest,job,stats,p)
    for method in p['methods']:
        scorer,mode=method.split('_')
        bundle=dict(models,critic=rank) if scorer=='rank' else models
        pol=R4Policy(geometry_from_config(c),p,mode,bundle,stats,{})
        m=evaluate(pol,c,ss,refs)
        m.update(name=method,seed=int(job),edits=np.bincount(pol.changed).tolist(),mean_scored=float(np.mean(pol.scored)))
        atomic_json(dest/(method+'.json'),m)


def launch():
    start=time.perf_counter();p=read(PREV/'protocol.json');prev=read(PREV/'summary.json')
    sources={s:{k:v['fit'][k] for k in ('model_sha256','labels_sha256')} for s,v in prev['results'].items()}
    p.update(version=OUT.name,test=[839000,839049],sources=sources,training={s:v['train'] for s,v in prev['results'].items()},
             methods=[a+'_'+b for a in ['base','rank'] for b in ['mlp','diffusion','diverse']],
             decision='Compare rank vs base for each generator; diverse vs diffusion under each scorer; matched MLP. Report every seed. Rule gate +0.5 pp, reward no lower, crashes <=5%. Exploratory; no retuning.',
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    if CONFIRM:
        old=read(PILOT/'protocol.json')
        assert all(p[k]==old[k] for k in p if k not in ('version','source'))
        p.update(test=[840000,840099],frozen_ranks=read(PILOT/'summary.json')['fits'],
                 decision='Primary: rank_diffusion vs base_diffusion, positive paired 95% lower bound and no mean reward loss. Secondary: rank_diverse vs rank_diffusion and rank_diffusion vs rank_mlp. Same gate vs strongest rule for each fit.')
    OUT.mkdir();atomic_json(OUT/'protocol.json',p)
    def run(job):
        with (OUT/(job+'.stderr')).open('xb') as err:
            subprocess.run([sys.executable,'-u',__file__,job]+(['--confirm'] if CONFIRM else []),check=True,stderr=err)
    with concurrent.futures.ThreadPoolExecutor(7) as pool:
        list(pool.map(run,['42','43','44','rule0','rule1','rule2','rule3']))
    atomic_json(OUT/'elapsed.json',dict(seconds=time.perf_counter()-start))

if __name__=='__main__':
    if not [x for x in sys.argv[1:] if x!='--confirm']:launch()
    else:worker(sys.argv[1])
