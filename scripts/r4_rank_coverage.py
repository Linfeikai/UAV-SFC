"""Offline one-step diagnostic only. Advance R4 regardless of the branch rewards."""
from r4_rank import BASE,PREV as OUT,PILOT,load_protocol,atomic_json
from scripts.r4_gate import load_fit,geometry_from_config
from algos.r4_policy import propose,choose,normalize,candidates
from algos.hotspot_controllers import HotspotFollower
from core.queued_sfc_env import QueuedSFCEnv
from core.mobile_hotspot_env import HotspotDynamics
import numpy as np,torch,copy,time

@torch.no_grad()
def main():
    start=time.perf_counter();torch.set_num_threads(1)
    p,c=load_protocol(OUT/'protocol.json');g=geometry_from_config(c)
    fits={k:load_fit((BASE if k=='42' else OUT/k)/'fit') for k in ('42','43','44')}
    ranks={}
    for k,(models,stats) in fits.items():
        net=copy.deepcopy(models['critic'])
        net.load_state_dict(torch.load(PILOT/k/'rank.pt',map_location='cpu',weights_only=True))
        ranks[k]=dict(models,critic=net.eval())
    rows=[];env=QueuedSFCEnv(c,HotspotDynamics(speed_m_s=0))
    try:
        for seed in range(838000,838010):
            obs,_=env.reset(seed=seed);follow=HotspotFollower(g,speed_limit=6.)
            for t in range(40):
                bundle=candidates(obs,g,follow(obs),4);actions,e,_,cond=bundle
                methods={};union={0}
                for k,(models,stats) in fits.items():
                    for mode in ('diffusion','diverse'):
                        ids=choose(mode,e,normalize(cond[None],stats['c']),models,p['budget']).tolist()
                        i,n,_=propose(mode,bundle,models,stats,p)
                        assert i in ids and len(ids)==n
                        rank_i,_,_=propose(mode,bundle,ranks[k],stats,p)
                        methods[k+'_'+mode]=dict(ids=ids,chosen=int(i),rank=int(rank_i),coverage=int((e[ids].sum(0)>0).sum()));union.update(ids)
                rewards={}
                for i in sorted(union):
                    branch=copy.deepcopy(env,{id(env.config):env.config,id(env.observation_space):env.observation_space,id(env.action_space):env.action_space,id(env.episode_arrivals):[]})
                    try:rewards[i]=float(branch.step(actions[i])[1])
                    finally:branch.close()
                for m in methods.values():
                    m['available']=max(rewards[i] for i in m['ids'])-rewards[0]
                    m['rank_gain']=rewards[m['rank']]-rewards[0]
                    m['realized']=rewards[m['chosen']]-rewards[0]
                rows.append(dict(seed=seed,step=t,methods=methods,rewards=rewards))
                obs,reward,done,trunc,_=env.step(actions[0]);assert abs(reward-rewards[0])<1e-6
                if done or trunc:break
    finally:env.close()
    summary={}
    for k in methods:
        a,b=np.array([[r['methods'][k][j] for j in ('available','realized')] for r in rows]).T
        summary[k]=dict(coverage=float(np.mean([r['methods'][k]['coverage'] for r in rows])),rank_gain=float(np.mean([r['methods'][k]['rank_gain'] for r in rows])),available=float(a.mean()),realized=float(b.mean()),missed=float((a-b).mean()),harmful=int((b<-.2).sum()))
    atomic_json(PILOT/'coverage.json',dict(rows=rows,summary=summary,branches=sum(len(r['rewards']) for r in rows),seconds=time.perf_counter()-start));print(summary)

if __name__=='__main__':main()
