"""Offline W1-state audit. Commit all choices before any counterfactual rollout."""
from v2_value import OUT,setup,sha,action,bundle,atomic_json,np,time,copy,DynamicSFC,HotspotFollower,json
from algos.v2_value_policy import networks,Selector
import torch


def main():
    start=time.perf_counter();torch.set_num_threads(1);p,c,g=setup();env=DynamicSFC(c);policies={}
    for s in p['training']:
        path=OUT/s/'models.pt';assert sha(path)==json.loads((OUT/s/'fit.json').read_text())['sha256']
        nets=networks(int(s));data=torch.load(path,map_location='cpu',weights_only=False)
        for k,m in nets.items():m.load_state_dict(data['weights'][k]);m.eval()
        for mode in ('mlp','diffusion'):
            policies[s+mode]=Selector(nets,data['stats'],mode,'six',3,1)
    records=[]
    try:
        for seed in range(847000,847010):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            for t in range(75):
                motion=f(obs);routes,x,ctx=bundle(obs,g,motion)
                if t%8==seed%8:
                    selected={k:pol(routes,x,ctx) for k,pol in policies.items()}
                    values={}
                    for i,route in enumerate(routes):
                        key=route.tobytes()
                        if key in values:continue
                        b=copy.deepcopy(env,{id(env.episode_arrivals):[]});follow=copy.deepcopy(f);v=0
                        try:
                            a=np.r_[motion,route]
                            for h in range(p['horizon']):
                                nxt,r,term,trunc,_=b.step(a);v+=p['gamma']**h*r
                                if term or trunc:break
                                if h+1<p['horizon']:
                                    m=follow(nxt);a=np.r_[m,bundle(nxt,g,m)[0][1]]
                        finally:b.close()
                        values[key]=v
                    y=[values[a.tobytes()] for a in routes]
                    records.append(dict(seed=seed,t=t,selected=selected,y=y))
                obs,_,term,trunc,_=env.step(np.r_[motion,routes[1]])
                assert not term and not trunc
    finally:env.close()
    stats={};y=np.array([r['y'] for r in records]);delta=y-y[:,1:2]
    for k in policies:
        ids=np.array([r['selected'][k] for r in records]);gain=delta[np.arange(len(ids)),ids]
        stats[k]=dict(changes=int((ids!=1).sum()),better=int((gain>.2).sum()),worse=int((gain<-.2).sum()),mean=float(gain.mean()))
    result=dict(states=len(records),opportunities=int((delta.max(1)>.2).sum()),stats=stats,seconds=time.perf_counter()-start)
    print(result);atomic_json(OUT/'audit.json',dict(result,records=records))

if __name__=='__main__':main()
