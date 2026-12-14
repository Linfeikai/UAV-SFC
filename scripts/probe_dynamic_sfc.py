"""Offline paired intervention: change a single placement, replay common future actions."""
from screen_dynamic_sfc import (OUT,load_protocol,geometry_from_config,DynamicSFC,HotspotFollower,
                                action,atomic_json,ledger_hash,copy,time,np)


def probe(env,obs,follower,g):
    sims=[copy.deepcopy(env) for _ in range(3)]
    follow=copy.deepcopy(follower)
    finished=[set() for _ in sims];later=set();returns=np.zeros(3)
    try:
        for t in range(8):
            common=action(obs,g,'track_sticky',follow)
            outcomes=[]
            for i,(sim,rule) in enumerate(zip(sims,('sticky','balance','fast'))):
                choice=common.copy()
                if i and t==0:
                    choice[2*g.n_uavs:]=action(obs,g,rule)[2*g.n_uavs:]
                nxt,r,term,trunc,info=sim.step(choice)
                assert not term and not trunc
                if not i: next_obs=nxt
                outcomes.append(info['mappings']);finished[i].update(info['finished']);returns[i]+=r
            if t==0:
                distinct=len({tuple(x.values()) for x in outcomes})
            else:
                assert outcomes[0]==outcomes[1]==outcomes[2]
                if t<=4:later.update(outcomes[0])
            obs=next_obs
        assert len({ledger_hash(s.episode_arrivals) for s in sims})==1
        return dict(routes=distinct,returns=returns.tolist(),completed=list(map(len,finished)),
                    later=len(later),later_completed=[len(x&later) for x in finished],
                    later_sets_differ=any((x&later)!=(finished[0]&later) for x in finished))
    finally:
        for s in sims:s.close()


def main():
    start=time.perf_counter();p,c=load_protocol(OUT/'protocol.json');g=geometry_from_config(c);results={}
    for case in ('no_carry','reference'):
        env=DynamicSFC(dict(c,**p['variants'][case]));rows=[]
        try:
            for seed in range(842000,842010):
                obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
                for step in range(71):
                    if step%10==0:
                        rows.append(dict(seed=seed,step=step,**probe(env,obs,f,g)))
                    obs,_,term,trunc,_=env.step(action(obs,g,'track_sticky',f))
                    assert not term and not trunc
        finally:env.close()
        counts=np.array([x['completed'] for x in rows]);next_counts=np.array([x['later_completed'] for x in rows])
        stats=dict(states=len(rows),different_routes=sum(x['routes']>1 for x in rows),
                   later_changed=sum(x['later_sets_differ'] for x in rows),
                   later_count_changed=int((np.ptp(next_counts,axis=1)>0).sum()),
                   better_than_rule=int((counts.max(1)>counts[:,0]).sum()),
                   extra_ex_post=int((counts.max(1)-counts[:,0]).sum()))
        print(case,stats,flush=True);results[case]=dict(stats=stats,rows=rows)
    atomic_json(OUT/'probe.json',dict(seconds=time.perf_counter()-start,results=results))

if __name__=='__main__':main()
