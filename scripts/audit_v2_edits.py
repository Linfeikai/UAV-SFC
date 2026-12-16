"""Common-state comparison, proposal quality vs action actually taken."""
from run_v2_edits import Local,Gate,DEST,GATES,read,setup,generator,torch,np,time,atomic_json,options,edit
from run_v2_local import DynamicSFC,HotspotFollower,bundle,uniform,propose,rollout


def main():
    start=time.perf_counter();torch.set_num_threads(1);p=read(DEST/'protocol.json');_,c,g=setup()
    policies={}
    for s in p['training']:
        model=generator(s,p)
        for mode in p['modes']:
            policies[s,mode]=Local(s,mode,p) if mode in ('mlp','diffusion') else Gate(s,'random' if mode=='random' else 'diffusion',model,p,GATES)
    env=DynamicSFC(c);rows=[]
    try:
        for seed in range(865000,865010):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            for gate in policies.values():gate.reset(seed)
            rng={s:np.random.default_rng([int(s),seed]) for s in p['training']}
            for t in range(75):
                m=f(obs);routes,_,ctx=bundle(obs,g,m);base=routes[1]
                if t%10==seed%10:
                    ids,x=options(obs,g,m,base);decisions={}
                    for (s,mode),gate in policies.items():
                        if mode=='random':plans=uniform(obs['support'],base,rng[s])
                        elif mode=='legacy':plans=propose(ctx,obs['support'],base,*gate.model)[1]
                        else:plans=[edit(base,i) for i in ids[gate.propose(x)]] if len(ids) else []
                        assert len(set(r.tobytes() for r in plans))==len(plans)==min(3,len(ids))
                        opts=[base]+plans;choice=gate.route(obs,g,m,base,ctx)
                        idx=next(i for i,r in enumerate(opts) if np.array_equal(r,choice))
                        decisions[s,mode]=opts,idx
                    values={}
                    for (s,mode),(opts,idx) in decisions.items():
                        for r in opts:
                            if r.tobytes() not in values:values[r.tobytes()]=rollout(env,f,g,m,r)
                        gains=[values[r.tobytes()]-values[base.tobytes()] for r in opts]
                        rows.append(dict(seed=seed,t=t,model=s,mode=mode,chosen=idx,gains=gains,
                                         edits=[int(np.argmax(r-base)) for r in opts[1:]]))
                obs,*_=env.step(np.r_[m,base])
    finally:env.close()
    stats={}
    for mode in p['modes']:
        group=[r for r in rows if r['mode']==mode];best=[max(r['gains']) for r in group]
        chosen=[r['gains'][r['chosen']] for r in group]
        stats[mode]=dict(n=len(group),opportunities=sum(x>0 for x in best),oracle=sum(best),
                         changes=sum(r['chosen']!=0 for r in group),better=sum(x>0 for x in chosen),
                         worse=sum(x<0 for x in chosen),net=sum(chosen))
    print(stats);atomic_json(DEST/'audit.json',dict(rows=rows,stats=stats,seconds=time.perf_counter()-start))

if __name__=='__main__':main()
