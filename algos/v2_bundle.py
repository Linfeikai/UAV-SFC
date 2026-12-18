"""Observation-only joint placements for the frozen five-aircraft V2 geometry."""
import numpy as np
from algos.hotspot_controllers import predicted_observation

# Backlog coefficient, first-link distance, cross-link distance. First is track_sticky.
WEIGHTS = np.array([[.35,4,1],[.1,4,.1],[.25,8,.1],[.5,12,.1],[.15,16,0],
                    [.5,5,0],[.8,10,.2],[.05,10,.5],[0,30,0],[.25,5,.5]],np.float64)


def bundle(obs,g,motion,weights=None):
    n,k,l=g.n_uavs,g.decision_tasks,g.max_vnf_len
    if (n,k,l)!=(5,5,5):raise ValueError('V2 geometry required')
    weights=WEIGHTS if weights is None else np.asarray(weights,dtype=np.float64)
    if weights.ndim!=2 or weights.shape[1]!=3:raise ValueError('weights must have shape [policies, 3]')
    state=predicted_observation(obs,motion,g)['state']
    pos=state[:10*n].reshape(n,10)[:,:2]
    off=10*n+g.grid_res**2*3
    tasks=state[off:off+5*k].reshape(k,5)
    cpu=obs['placement_context'].reshape(k,l,n+1)[:,:,:n]*(g.slot_duration-g.dt_fly)
    mask=obs['support'].astype(bool)
    size=len(weights); rows=np.arange(size)
    base=obs['backlog_s']; work=np.tile(base,(size,1))
    routes=np.zeros((size,k,l,n),np.float32)
    batch=np.zeros((size,k,5))
    for i in range(k):
        origin=tasks[i,:2]
        for j in range(l):
            if not mask[i,j].any():break
            distance=np.linalg.norm(pos[None]-origin.reshape(-1,1,2),axis=2)
            if j==0:distance=np.broadcast_to(distance,(size,n))
            cost=cpu[i,j]+weights[:,0,None]*work+weights[:,1 if j==0 else 2,None]*distance
            u=np.where(mask[i,j],cost,np.inf).argmin(1)
            routes[rows,i,j,u]=1
            seconds=cpu[i,j,u];d=distance[rows,u]
            batch[:,i,0]+=seconds
            batch[:,i,1 if j==0 else 2]+=d
            batch[:,i,3]+=seconds*work[rows,u]
            batch[:,i,4]+=int(j>0)*(d>0)
            work[rows,u]+=seconds;origin=pos[u]
    # Expected uplink time under the public V2 channel parameters (2 MHz, 60 m).
    dist=np.hypot(np.maximum(1,batch[:,:,1]*500),60)
    los=1/(1+9.61*np.exp(-.16*(np.degrees(np.arcsin(60/dist))-9.61)))
    loss=28*np.log10(4*np.pi*8*dist)+22-16*los
    noise=10**((-174+10*np.log10(2e6)+10)/10)/1000
    upload=tasks[:,2]*1.5e6/(2e6*np.log2(1+.2*10**(-loss/10)/noise))
    slack=tasks[:,4]*6-batch[:,:,0]-upload-.05*batch[:,:,4]
    features=np.column_stack([work,work.max(1),work.std(1),batch.sum(1),upload.clip(0,10).sum(1),
        np.maximum(0,-slack).clip(0,10).sum(1),np.minimum(1,slack).clip(-3,1).sum(1),
        (slack<0).sum(1),np.square(work).sum(1),batch.max(1)])
    x=np.column_stack([features,features-features[:1]]).astype(np.float32)
    context=np.r_[base,tasks[:,2:].ravel(),x[:,:features.shape[1]].ravel()].astype(np.float32)
    return routes.reshape(size,-1),x,context
