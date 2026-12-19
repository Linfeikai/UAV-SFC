"""Check first-action credit by holding the continuation policy fixed."""
import copy
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from dual_chunk import (OUT,C,G,DynamicSFC,HotspotFollower,bundle,context,atomic_json,action)


def replay(seed):
    env = DynamicSFC(C)
    obs,_ = env.reset(seed=seed)
    follower = HotspotFollower(G)
    d = np.load(OUT/f'{seed}.npz')
    rows = []
    try:
        for t in range(75):
            motion = follower(obs)
            routes = bundle(obs,G,motion)[0]
            if t%6==seed%6:
                i = len(rows)
                assert np.array_equal(context(obs,motion),d['x'][i])
                first = d['a'][i,:,0]
                y = d['y'][i]
                unique,inv = np.unique(first,axis=0,return_inverse=True)
                inv = inv.ravel()
                values = []
                for tok in unique:
                    b = copy.deepcopy(env,{id(env.episode_arrivals):[],id(env.config):env.config,
                        id(env.observation_space):env.observation_space,id(env.action_space):env.action_space})
                    f = copy.deepcopy(follower)
                    a = np.r_[motion,(tok[...,None]==np.arange(5)).astype('f').ravel()]
                    value = 0.
                    try:
                        for h in range(6):
                            o,r,term,_,_ = b.step(a)
                            assert not term
                            value += r
                            if h<5:
                                a = action(o,G,'track_sticky',f)
                    finally:
                        b.close()
                    values.append(value)
                v = np.array(values)[inv]
                assert abs(v[0]-y[0])<1e-5
                top = torch.tensor(y).topk(4).indices.numpy()
                rows.append(dict(seed=seed,step=t,unique=len(unique),top_first=len(set(inv[top])),
                    top_full=len(np.unique(d['a'][i,top],axis=0)),
                    spread=float(np.ptp(y[inv==inv[y.argmax()]])),original=y.tolist(),
                    fixed=v.tolist(),regret=float(v.max()-v[y.argmax()]),
                    loss_vs_sticky=float(v[0]-v[y.argmax()]),headroom=float(v.max()-v[0])))
            obs,*_ = env.step(np.r_[motion,routes[1]])
    finally:
        env.close()
    return rows


if __name__=='__main__':
    start = time.perf_counter()
    with ProcessPoolExecutor(6) as pool:
        rows = sum(pool.map(replay,range(870000,870021)),[])
    means = {k:np.mean([r[k] for r in rows]) for k in
        ('top_first','top_full','spread','regret','loss_vs_sticky','headroom')}
    stats = dict(means=means,states=len(rows),branches=sum(r['unique'] for r in rows),
        missed=sum(r['regret']>1e-5 for r in rows),seconds=time.perf_counter()-start)
    print(stats)
    atomic_json(OUT/'credit.json',dict(stats=stats,rows=rows))
