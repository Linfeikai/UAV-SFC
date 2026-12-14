"""Offline W1-state audit. Commit all choices before any counterfactual rollout."""
from v2_value import OUT,setup,sha,action,bundle,atomic_json,np,time,copy,DynamicSFC,HotspotFollower,json
from algos.v2_value_policy import networks,Selector
import torch
import sys


def trace_choices(policies,routes,x,ctx):
    # Capture the actual shortlist without changing the frozen inference code.
    ids=[]
    def capture(frame,event,arg):
        if event=='return' and frame.f_code is Selector.__call__.__wrapped__.__code__:
            ids.append(frame.f_locals['ids'].tolist())
    old=sys.getprofile()
    try:
        sys.setprofile(capture)
        selected={k:pol(routes,x,ctx) for k,pol in policies.items()}
    finally:sys.setprofile(old)
    assert len(ids)==len(selected)
    choices=dict(zip(selected,ids))
    assert all(1 in choices[k] and v in choices[k] for k,v in selected.items())
    return selected,choices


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
                    selected,choices=trace_choices(policies,routes,x,ctx)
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
                    records.append(dict(seed=seed,t=t,selected=selected,y=y,choices=choices))
                obs,_,term,trunc,_=env.step(np.r_[motion,routes[1]])
                assert not term and not trunc
    finally:env.close()
    stats={};y=np.array([r['y'] for r in records]);delta=y-y[:,1:2]
    for k in policies:
        ids=np.array([r['selected'][k] for r in records]);gain=delta[np.arange(len(ids)),ids]
        short=sum(int(d[r['choices'][k]].max()>.2) for r,d in zip(records,delta))
        stats[k]=dict(short=short,changes=int((ids!=1).sum()),better=int((gain>.2).sum()),worse=int((gain<-.2).sum()),mean=float(gain.mean()))
    result=dict(states=len(records),opportunities=int((delta.max(1)>.2).sum()),stats=stats,seconds=time.perf_counter()-start)
    prior=json.loads((OUT/'audit.json').read_text())['records']
    assert len(records)==len(prior) and all(all(r[k]==v for k,v in a.items()) for r,a in zip(records,prior))
    print(result);atomic_json(OUT/'shortlist.json',dict(result,records=records))

if __name__=='__main__':main()
