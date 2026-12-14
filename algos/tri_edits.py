"""Public observation-only local action set for tri_queue_v1."""
import numpy as np
from itertools import combinations
from algos.hotspot_controllers import predicted_observation
from algos.placement_candidates import placement_candidates


def decode(preferred,context):
    # Match the public capacity fallback, including descending tie order.
    m=preferred.copy(); rem=np.ones((len(m),3)); idx=np.arange(len(m))
    for j in np.flatnonzero(context[:,3]>.5):
        demand=context[j,:3]; feasible=rem>=demand
        alt=2-feasible[:,::-1].argmax(1)
        change=~feasible[idx,m[:,j]] & feasible.any(1)
        m[change,j]=alt[change]
        rem[idx,m[:,j]]-=demand[m[:,j]]
    return m


def candidates(obs,g,motion,anchor=0):
    if (g.n_uavs,g.decision_tasks,g.max_vnf_len)!=(3,3,4): raise ValueError('tri_queue_v1 only')
    po=predicted_observation(obs,motion,g); raw=placement_candidates(po,g)[anchor]
    ctx=po['placement_context'].reshape(12,4); valid=ctx[:,3]>.5
    base=decode(raw[6:].reshape(1,12,3).argmax(-1),ctx)[0]
    options=[(j,u) for j in np.flatnonzero(valid) for u in range(3) if u!=base[j]]
    pairs=[(a,b) for a,b in combinations(options,2) if a[0]!=b[0]]
    m=np.tile(base,(1+len(options)+len(pairs),1))
    for i,(j,u) in enumerate(options,1):m[i,j]=u
    for i,((j,u),(l,v)) in enumerate(pairs,1+len(options)):m[i,j]=u;m[i,l]=v
    # Drop proposals that would trigger further capacity edits. Base remains first.
    m=m[(decode(m,ctx)==m).all(1)]
    one=np.eye(3,dtype=np.float32)[m]*valid[None,:,None]
    actions=np.empty((len(m),42),np.float32);actions[:,:6]=motion;actions[:,6:]=one.reshape(len(m),36)-.5
    edits=(one*(m!=base)[...,None]).reshape(len(m),36)
    state=po['state']; pos=state[:30].reshape(3,10)[:,:2]; tasks=state[57:72].reshape(3,5)
    work=(one*ctx[None,:,:3]).reshape(-1,3,4,3); chain=work.sum(2); total=chain.sum(1)
    other=(total[:,None,:]-chain)[:,:,None,:]*one.reshape(-1,3,4,3)
    loc=pos[m].reshape(-1,3,4,2); uplink=np.linalg.norm(loc[:,:,0]-tasks[None,:,:2],axis=-1)
    hops=np.linalg.norm(np.diff(loc,axis=2),axis=-1)*valid.reshape(3,4)[None,:,1:]
    features=np.concatenate([v.reshape(len(m),-1) for v in (one,work.sum(-1),chain,total,
        other.sum(-1),uplink,hops,work.sum(-1).cumsum(2))],1).astype(np.float32)
    cond=np.r_[ctx.ravel(),tasks.ravel(),pos.ravel(),features[0]].astype(np.float32)
    return actions,edits,features,cond
