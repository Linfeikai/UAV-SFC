"""Matched held-out proposal audit. Choices recorded before counterfactual simulation."""
from run_v2_local import (setup,read,DEST,DynamicSFC,HotspotFollower,bundle,torch,np,Gate,generator,
                          uniform,propose,rollout,time,atomic_json)


def main():
    start=time.perf_counter();torch.set_num_threads(1);p=read(DEST/'protocol.json');_,c,g=setup()
    gates={}
    for s in p['training']:
        model=generator(s,p)
        for mode in p['modes']:gates[s,mode]=Gate(s,mode,model,p)
    env=DynamicSFC(c);rows=[]
    try:
        for seed in range(856000,856012):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            for gate in gates.values():gate.reset(seed)
            rngs={s:np.random.default_rng([int(s),seed]) for s in p['training']}
            for t in range(75):
                m=f(obs);routes,_,ctx=bundle(obs,g,m);base=routes[1]
                if t%10==seed%10:
                    decisions={}
                    for (s,mode),gate in gates.items():
                        plans=uniform(obs['support'],base,rngs[s]) if mode=='random' else propose(ctx,obs['support'],base,*gate.model)[1]
                        assert len(plans)==min(3,int(obs['support'].sum()-base.sum()))
                        assert len(set(r.tobytes() for r in plans))==len(plans)
                        for r in plans:
                            assert (r<=obs['support'].ravel()).all() and np.count_nonzero(r-base)==2
                            assert np.array_equal(r.reshape(25,5).sum(1),base.reshape(25,5).sum(1))
                        options=[base]+plans;chosen=gate.route(obs,g,m,base,ctx)
                        idx=next(i for i,r in enumerate(options) if np.array_equal(r,chosen))
                        decisions[s,mode]=options,idx
                    vals={}
                    for (s,mode),(options,idx) in decisions.items():
                        for r in options:
                            if r.tobytes() not in vals:vals[r.tobytes()]=rollout(env,f,g,m,r)
                        gains=[vals[r.tobytes()]-vals[base.tobytes()] for r in options]
                        rows.append(dict(seed=seed,t=t,model=s,mode=mode,gains=gains,chosen=idx))
                obs,*_=env.step(np.r_[m,base])
    finally:env.close()
    stats={}
    for mode in p['modes']:
        group=[r for r in rows if r['mode']==mode];best=[max(r['gains']) for r in group];chosen=[r['gains'][r['chosen']] for r in group]
        stats[mode]=dict(n=len(group),opportunities=sum(x>0 for x in best),oracle=sum(best),switches=sum(r['chosen']!=0 for r in group),
            better=sum(x>0 for x in chosen),worse=sum(x<0 for x in chosen),net=sum(chosen))
    print(stats);atomic_json(DEST/'audit.json',dict(stats=stats,rows=rows,seconds=time.perf_counter()-start))

if __name__=='__main__':main()
