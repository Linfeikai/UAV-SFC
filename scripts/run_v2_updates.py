"""V2 single edits: fixed 900 states, paired update and acceptance ablations."""
from run_v2_local import (DEST as OLD,setup,sha,read,Gate,network,generator,
                          torch,np,atomic_json,evaluate,report,sys,time,subprocess,concurrent)
import torch.nn as nn

SRC=OLD.parent/'v2_scale_v1'
DEST=OLD.parent/'v2_updates_v1'


def fit(s,p):
    start=time.perf_counter();d=DEST/s;src=SRC/s
    meta=read(src/'fit.json');assert sha(src/'labels.npz')==meta['labels'] and sha(src/'gate.pt')==meta['gate']
    prior=torch.load(src/'gate.pt',map_location='cpu',weights_only=False)
    with np.load(src/'labels.npz') as data:
        x,y,rows=(data[k] for k in ('x','y','rows'))
    assert len(rows)==900 and set(rows[:,0])==set(range(*p['training'][s]))
    assert not set(rows[:,0]).intersection(range(*p['test']))
    mu=x.mean(0);std=x.std(0).clip(.01);z=torch.from_numpy((x-mu)/std);target=torch.from_numpy(y)
    for k,v in [('mu',mu),('std',std)]:np.testing.assert_array_equal(prior[k],v)
    torch.manual_seed(int(s));net=network(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002)
    margins={}
    for step in range(1,p['updates']+1):
        idx=torch.randint(len(x),(64,));loss=(net(z[idx]).flatten()-target[idx]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if step not in (300,900):continue
        if step==300:
            for k,v in net.state_dict().items():assert torch.equal(v,prior['weights'][k])
        with torch.no_grad():scores=net(z).flatten().numpy()
        # One shared cutoff for both proposal sources; no test outcomes used.
        maxima=[scores[i+j*n:i+(j+1)*n].max() if n else -1e6 for _,_,i,n in rows for j in range(2)]
        margins[str(step)]=max(0.,float(np.quantile(maxima,.7)))
    torch.save(dict(mu=mu,std=std,weights=net.state_dict()),d/'gate.pt')
    atomic_json(d/'fit.json',dict(gate=sha(d/'gate.pt'),labels=meta['labels'],exact300=True,
                                  margins=margins,seconds=time.perf_counter()-start))


def worker(job):
    torch.set_num_threads(1);p=read(DEST/'protocol.json');_,c,g=setup()
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    s,phase=job.split('_')
    if phase=='fit':return fit(s,p)
    model=generator(s,p);root=OLD if phase=='old' else SRC if phase.startswith('300') else DEST
    for mode in p['modes']:
        gate=Gate(s,mode,model,p,root)
        if phase.endswith('cal'):gate.margin=read(DEST/s/'fit.json')['margins'][phase[:3]]
        name=mode+'_'+phase;res=evaluate(name,p,c,g,gate)
        for row in res['rows']:row['changed_vs_w0']=row.pop('changed')
        res.update(model_sha256=p['models'][s],gate_sha256=gate.h,margin=gate.margin,
                   mean_candidates=float(np.mean(gate.sizes)),switches=sum(len(r['changes_vs_w1']) for r in res['rows']))
        atomic_json(DEST/s/(name+'.json'),res)


def launch():
    start=time.perf_counter();p=read(SRC/'protocol.json')
    p.update(version=DEST.name,test=[860000,860100],updates=900,scorers=['old','300','900','300cal','900cal'],
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Old: 300 states/300 updates. Others: 900 states, 300 or 900 updates. Fixed .2 or pooled training q70 clamped at 0. Primary: diffusion 900 vs 300, cal vs fixed. Each seed >= best rule +0.5pp, no lower reward, crash <=5%.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:(DEST/s).mkdir()
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        jobs=[pool.submit(run,s+'_fit') for s in p['training']]
        rules=[pool.submit(run,'r'+str(i)) for i in range(4)]
        for f in jobs:f.result()
        runs=[pool.submit(run,s+'_'+k) for k in p['scorers'] for s in p['training']]
        for f in rules+runs:f.result()
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    pairs=[(m+'_'+a,m+'_'+b) for m in p['modes'] for a,b in [('900','300'),('900cal','300cal'),('300cal','300'),('900cal','900'),('900','old'),('900cal','old')]]
    report(DEST,pairs+[('diffusion_'+k,'random_'+k) for k in p['scorers']])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
