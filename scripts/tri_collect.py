"""Training-only local counterfactual labels, never called during evaluation."""
import sys,copy,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.tri_rules import OUT,PROTO,load_protocol,atomic_json
from core.queued_sfc_env import QueuedSFCEnv
from algos.hotspot_controllers import HotspotFollower
from algos.hotspot_shared_motion import geometry_from_config
from algos.tri_edits import candidates


def collect(PROTO=PROTO,OUT=OUT):
    p,c=load_protocol(PROTO);assert p['status']=='open' and PROTO.read_bytes()==(OUT/'protocol.json').read_bytes()
    dest=OUT/'data';dest.mkdir(exist_ok=False);start=time.perf_counter()
    c['RECORD_DEPLOYMENT']=True;env=QueuedSFCEnv(c);g=geometry_from_config(c)
    rng=np.random.default_rng(p['seed']); xs=[];es=[];cs=[];ys=[];o=[0]
    try:
        for seed in range(p['train'][0],p['train'][1]+1):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            while True:
                a,e,x,cond=candidates(obs,g,f(obs),p.get('anchor',0)); count=e.sum(1)
                single=rng.permutation(np.flatnonzero(count==1))[:8]
                pool=np.setdiff1d(np.arange(1,len(a)),single)
                ids=np.r_[0,single,rng.permutation(pool)[:p['labels_per_state']-len(single)]]
                labels=[]
                for i in ids:
                    memo={id(env.config):env.config,id(env.observation_space):env.observation_space,
                          id(env.action_space):env.action_space,id(env.episode_arrivals):[]}
                    branch=copy.deepcopy(env,memo)
                    try:
                        _,reward,_,_,info=branch.step(a[i]);labels.append(reward)
                        for k,(ue,task) in enumerate(env.current_cand_tasks[:3]):
                            executed=info['detailed_mappings'][ue]
                            assert list(a[i,6:].reshape(3,4,3)[k,:len(executed)].argmax(1))==list(executed)
                    finally:branch.close()
                xs.append(x[ids]);es.append(e[ids]);cs.append(cond);ys.extend(labels);o.append(len(ys))
                choice=0 if seed%2 else np.argmax(labels)
                obs,_,done,trunc,_=env.step(a[ids[choice]])
                if done or trunc:break
            print(seed,len(cs),len(ys),flush=True)
    finally:env.close()
    np.savez_compressed(dest/'labels.npz',x=np.concatenate(xs),e=np.concatenate(es),c=np.stack(cs),y=np.array(ys,np.float32),o=o)
    atomic_json(dest/'cost.json',dict(seconds=time.perf_counter()-start,states=len(cs),training_only_branches=len(ys),mapping_checked=True))

if __name__=='__main__':collect()
