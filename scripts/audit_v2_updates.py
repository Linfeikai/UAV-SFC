"""Evaluate all frozen gates on identical state/candidate pairs, using offline outcomes only."""
from run_v2_updates import DEST,OLD,SRC,Gate,setup,read,torch,np,time,generator,atomic_json
from run_v2_local import DynamicSFC,HotspotFollower,bundle,uniform,propose,features,rollout


@torch.no_grad()
def main():
    start=time.perf_counter();torch.set_num_threads(1)
    p=read(DEST/'protocol.json');_,c,g=setup();env=DynamicSFC(c)
    models={s:generator(s,p) for s in p['training']};gates={}
    for s,model in models.items():
        for phase in p['scorers']:
            root=OLD if phase=='old' else SRC if phase.startswith('300') else DEST
            gate=Gate(s,'diffusion',model,p,root)
            if phase.endswith('cal'):gate.margin=read(DEST/s/'fit.json')['margins'][phase[:3]]
            gates[s,phase]=gate
    rows=[]
    try:
        for seed in range(861000,861016):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            rng={s:np.random.default_rng([int(s),seed]) for s in models}
            for t in range(75):
                m=f(obs);routes,_,ctx=bundle(obs,g,m);base=routes[1]
                if t%10==seed%10:
                    cache={}
                    for s,model in models.items():
                        diff=propose(ctx,obs['support'],base,*model)[1]
                        rand=uniform(obs['support'],base,rng[s]);assert len(diff)==len(rand)
                        for mode,plans in [('diffusion',diff),('random',rand)]:
                            choices={};scores={}
                            for phase in p['scorers']:
                                gate=gates[s,phase];i=0
                                if plans:
                                    x=features(obs,g,m,base,plans)
                                    y=gate.net(torch.from_numpy((x-gate.mu)/gate.std)).flatten()
                                    scores[phase]=y.tolist()
                                    if y.max()>gate.margin:i=1+int(y.argmax())
                                choices[phase]=i
                            for r in [base]+plans:
                                if r.tobytes() not in cache:cache[r.tobytes()]=rollout(env,f,g,m,r)
                            gains=[0]+[cache[r.tobytes()]-cache[base.tobytes()] for r in plans]
                            rows.append(dict(seed=seed,t=t,s=s,mode=mode,choices=choices,scores=scores,gains=gains))
                obs,*_=env.step(np.r_[m,base])
    finally:env.close()
    stats={}
    for mode in p['modes']:
        group=[r for r in rows if r['mode']==mode]
        for k in p['scorers']:
            gains=[r['gains'][r['choices'][k]] for r in group if r['choices'][k]]
            stats[mode+'_'+k]=dict(n=len(group),changes=len(gains),better=sum(x>0 for x in gains),
                                   worse=sum(x<0 for x in gains),net=sum(gains))
    print(stats);atomic_json(DEST/'audit.json',dict(stats=stats,rows=rows,seconds=time.perf_counter()-start))

if __name__=='__main__':main()
