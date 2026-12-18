"""Cross generator/acceptance-gate combinations on a fresh cohort."""
from run_v2_updates import SRC,read,sha,setup,atomic_json,evaluate,sys,time,subprocess,concurrent,torch,np
from run_v2_local import generator,Gate,features,uniform
from algos.v2_edit_generator import Proposer,options,edit

DEST=SRC.parent/'v2_cross_v1'
EDIT_ROOT=SRC.parent/'v2_edit_v1'
NEW_GATE=SRC.parent/'v2_updates_v1'
OLD_GATE=SRC.parent/'v2_local_v1'

class Cross(Gate):
    def __init__(self,s,proposal,gate_root,p):
        # Base loader reads gate statistics/weights from selected root.
        super().__init__(s,'random',None,p,gate_root)
        self.proposal=proposal
        self.gate_root=gate_root
        self.edit_sha=None
        if proposal in ('diffusion','mlp'):
            f=EDIT_ROOT/s/'edits.pt'
            self.edit_sha=sha(f)
            a=torch.load(f,map_location='cpu',weights_only=False)
            self.proposer=Proposer(a,proposal)
        elif proposal=='legacy':
            self.model=generator(s,p)
        else:
            self.model=None

    @torch.no_grad()
    def route(self,obs,g,m,base,ctx):
        self.t+=1
        if self.proposal in ('diffusion','mlp'):
            ids,x=options(obs,g,m,base)
            if not len(ids):
                self.sizes.append(1); return base
            selected=self.proposer(x)
            plans=[edit(base,ids[k]) for k in selected]
        elif self.proposal=='legacy':
            plans=__import__('probe_v2_routes').propose(ctx,obs['support'],base,*self.model)[1]
        else:
            plans=uniform(obs['support'],base,self.rng)
        self.sizes.append(len(plans)+1)
        if not plans:return base
        actual=features(obs,g,m,base,plans)
        scores=self.net(torch.from_numpy((actual-self.mu)/self.std)).flatten()
        if scores.max()<=self.margin:return base
        self.changes.append(self.t)
        return plans[int(scores.argmax())]

def worker(job):
    torch.set_num_threads(1);p=read(DEST/'protocol.json');_,c,g=setup()
    if job.startswith('r'):
        for name in p['baselines'][int(job[-1])::4]:atomic_json(DEST/(name+'.json'),evaluate(name,p,c,g))
        return
    s,proposal,gate_name=job.split('_')
    root=NEW_GATE if gate_name=='new' else OLD_GATE
    gate=Cross(s,proposal,root,p)
    key=f'{proposal}_{gate_name}'
    res=evaluate(key,p,c,g,gate)
    for row in res['rows']:row['changed_vs_w0']=row.pop('changed')
    res.update(model_sha256=p['models'][s],gate_sha256=gate.h,gate_name=gate_name,
               mean_candidates=float(np.mean(gate.sizes)),switches=sum(len(r['changes_vs_w1']) for r in res['rows']),
               edit_sha256=gate.edit_sha)
    atomic_json(DEST/s/(key+'.json'),res)

def launch():
    start=time.perf_counter();p=read(EDIT_ROOT/'protocol.json')
    proposals=['diffusion','mlp','random','legacy'];gates=['old','new']
    modes=[f'{a}_{b}' for a in proposals for b in gates]
    p.update(version=DEST.name,test=[867000,867100],modes=modes,scorers=['fixed'],
             gates={s:read(NEW_GATE/s/'fit.json')['gate'] for s in p['training']},
             old_gates={s:read(OLD_GATE/s/'fit.json')['gate'] for s in p['training']},
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Fresh cohort. Same proposer evaluated with old 300-step and new 900-step frozen acceptance gates; no retraining or tuning. Goal is attribution of gain to generator vs scorer.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:(DEST/s).mkdir()
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        jobs=[pool.submit(run,'r'+str(i)) for i in range(4)]
        jobs.extend(pool.submit(run,f'{s}_{m}') for s in p['training'] for m in modes)
        for f in jobs:f.result()
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    # Custom compact aggregate in report script below.

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
