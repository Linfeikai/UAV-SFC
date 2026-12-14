"""Paired offline one- and three-step edits followed by the same R4 rule."""
import copy,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.r4_prepare import OUT,PROTO,load_protocol,atomic_json
from scripts.tri_pilot import sha,nets,geometry_from_config
from algos.r4_policy import propose,veto_net,candidates
from algos.hotspot_controllers import HotspotFollower,controlled_placement_candidates
from core.queued_sfc_env import QueuedSFCEnv


def load_fit(folder):
    f=folder/'models.pt';assert sha(f)==json.loads((folder/'fit.json').read_text())['model_sha256']
    fit=torch.load(f,map_location='cpu',weights_only=False);stats=fit['stats']
    models=nets(len(stats['c'][0]),len(stats['x'][0]))
    for k,m in models.items():m.load_state_dict(fit['weights'][k]);m.eval()
    return models,stats


def rollout(env,follower,g,action):
    branch=copy.deepcopy(env,{id(env.config):env.config,id(env.episode_arrivals):[]})
    follow=copy.deepcopy(follower);rewards=[]
    try:
        for t in range(3):
            if t:action=controlled_placement_candidates(obs,g,follow)[4]
            obs,r,done,trunc,_=branch.step(action);rewards.append(r)
            if done or trunc:break
    finally:branch.close()
    return np.array([rewards[0],sum(v*.95**j for j,v in enumerate(rewards))]),len(rewards)


def main():
    torch.set_num_threads(2);start=time.perf_counter();p,c=load_protocol(PROTO)
    assert p['status']=='open' and PROTO.read_bytes()==(OUT/'protocol.json').read_bytes()
    models,stats=load_fit(OUT/'fit');dest=OUT/'gate';dest.mkdir()
    env=QueuedSFCEnv(c);g=geometry_from_config(c);xs=[];ys=[];steps=0;records=[]
    try:
        for seed in range(p['gate_train'][0],p['gate_train'][1]+1):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            while True:
                bundle=candidates(obs,g,f(obs),4);cache={}
                for mode in ['mlp','diffusion']:
                    i,_,ctx=propose(mode,bundle,models,stats,p)
                    if not i:continue
                    for j in (0,i):
                        if j not in cache:
                            cache[j],cost=rollout(env,f,g,bundle[0][j]);steps+=cost
                    xs.append(ctx.numpy());ys.append(cache[i]-cache[0]);records.append([seed,env.current_step,mode,i])
                obs,rew,done,trunc,_=env.step(bundle[0][0])
                if cache:assert abs(cache[0][0]-rew)<1e-6
                if done or trunc:break
            print(seed,len(xs),steps,flush=True)
    finally:env.close()
    x=torch.from_numpy(np.stack(xs));y=torch.from_numpy(np.stack(ys)).float()
    np.savez_compressed(dest/'pairs.npz',x=x.numpy(),y=y.numpy(),records=np.asarray(records))
    weights={}
    for col,name in enumerate(['keep','three']):
        torch.manual_seed(p['seed']);net=veto_net(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001)
        for _ in range(300):
            ids=torch.randint(len(x),(128,));loss=(net(x[ids]).flatten()-y[ids,col]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        weights[name]=net.state_dict()
    torch.save(dict(width=x.shape[1],weights=weights),dest/'gates.pt')
    diff=(y[:,1]-y[:,0]).abs()
    result=dict(states=640,proposals=len(x),extra_steps=steps,seconds=time.perf_counter()-start,
        future_difference_max=float(diff.max()),future_difference_mean=float(diff.mean()),
        sign_changes=int(((y[:,0]>0)!=(y[:,1]>0)).sum()),sha256=sha(dest/'gates.pt'))
    atomic_json(dest/'cost.json',result);print(result)

if __name__=='__main__':main()
