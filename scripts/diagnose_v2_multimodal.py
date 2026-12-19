"""Pilot: measure whether full 6-step feasible deployment chunks are multimodal in V2."""
from pathlib import Path
import sys,time,copy,hashlib,json,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.screen_dynamic_sfc import ROOT,action,load_protocol
from scripts.v2_value import DynamicSFC,HotspotFollower,sha
from algos.v2_bundle import WEIGHTS,bundle
from scripts.experiment_monitor import atomic_json

DEFAULT_DEST=ROOT/'experiments/research_20261218/v2_multimodal_pilot_v3'
RULES=['nearest','fast','balance','sticky','track_balance','track_sticky']
# Ten W1 bundle weight vectors, evaluated via the exact production bundle.
NSEQ=96;H=6;SEEDS=range(869300,869332);STEPS_PER_EP=11
MIRROR=np.array([3,4,2,0,1],dtype=int)
VOCAB=WEIGHTS.copy()

def action_for(obs,g,rule,f):
    # The V2 benchmark's six named deployment rules; retain production movement semantics.
    return action(obs,g,rule,f)

def clone_state(env):return copy.deepcopy(env,{id(env.episode_arrivals):[]})

def rollout_chunk(env,g,seq):
    b=clone_state(env);f=HotspotFollower(g,speed_limit=6.);tot={'completed':0,'reward':0.,'energy':0.,'crash':0}
    routes=[]
    try:
        for idx in seq:
            obs=b._get_obs();motion=f(obs)
            route=bundle(obs,g,motion,VOCAB)[0][int(idx)].copy()
            if len(VOCAB)==2*len(WEIGHTS) and idx>=len(WEIGHTS):
                route=route.reshape(g.decision_tasks,g.max_vnf_len,g.n_uavs)[:,:,MIRROR].reshape(-1)
                assert not np.any(route.reshape(obs['support'].shape)>obs['support'])
            a=np.r_[motion,route]
            routes.append(a[2*g.n_uavs:])
            obs,r,term,trunc,m=b.step(a);tot['completed']+=int(m['completed']);tot['reward']+=float(r);tot['energy']+=float(m['energy']);tot['crash']+=int(term)
            if term or trunc:break
    finally:b.close()
    return tot,np.concatenate(routes) if routes else np.zeros(0,np.float32)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='conf/scenarios/dual_hotspot_symmetric_v1.json')
    parser.add_argument('--out',default=str(DEFAULT_DEST))
    parser.add_argument('--vocab',choices=['rules','grid','symmetric'],default='rules')
    args=parser.parse_args()
    global VOCAB
    if args.vocab=='symmetric':
        VOCAB=np.vstack([WEIGHTS,WEIGHTS])
    elif args.vocab=='grid':
        from itertools import product
        grid=np.array(list(product([0.0,0.1,0.35,0.8],[2.0,4.0,8.0,16.0],[0.0,0.1,0.5])),dtype=np.float64)
        allw=np.vstack([WEIGHTS,grid]);VOCAB=np.unique(allw,axis=0)
    config_path=(ROOT/args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    dest=Path(args.out)
    start=time.perf_counter();torch_threads()
    from scripts.screen_queued_scenario import load_protocol as load_env_config
    _,c=load_env_config(config_path)
    from algos.hotspot_shared_motion import geometry_from_config
    g=geometry_from_config(c)
    conf_hash=sha(config_path)
    rng=np.random.default_rng(20261218);base_seq=np.full(H,3,dtype=int)
    # Use all 10 feasible bundle rules as the action token vocabulary.
    from algos.v2_bundle import bundle
    rows=[];env=DynamicSFC(c)
    try:
        for seed in SEEDS:
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            for step in range(STEPS_PER_EP):
                if step%10==0:
                    # One common candidate set per state: ten constant modes, one-step switches,
                    # plus reproducibly sampled 6-step mixtures.
                    mandatory=[tuple([i]*H) for i in range(len(VOCAB))]
                    # Keep the constant anchors, then sample diverse full chunks from the same
                    # policy-token vocabulary. The exact candidate budget is fixed across ablations.
                    candidates=set(mandatory)
                    while len(candidates)<NSEQ:
                        q=tuple(rng.integers(0,len(VOCAB),size=H).tolist())
                        if q not in candidates:candidates.add(q)
                    cand=mandatory+[q for q in sorted(candidates) if q not in mandatory]
                    results=[];plans=[]
                    for seq in cand:
                        score,plan=rollout_chunk(env,g,seq);results.append(score);plans.append(plan)
                    completions=np.array([x['completed'] for x in results]);rewards=np.array([x['reward'] for x in results])
                    max_completed=int(completions.max())
                    max_completion_reward=float(rewards[completions==max_completed].max())
                    best=int(np.lexsort((rewards,completions))[-1])
                    top=np.flatnonzero(completions>=max_completed-1)
                    def hd(i,j):
                        a,b=plans[i],plans[j];n=min(len(a),len(b));return float(np.count_nonzero(a[:n]!=b[:n])/max(1,n))
                    mode_data={}
                    for reward_gap in (0.0,1.0,2.0,4.0):
                        qualified=[int(i) for i in top if rewards[i]>=max_completion_reward-reward_gap]
                        ordered=sorted(qualified,key=lambda i:(-completions[i],-rewards[i],i))
                        reps=[]
                        for i in ordered:
                            if all(hd(i,j)>=.10 for j in reps):reps.append(i)
                        mode_data[str(reward_gap)]=[dict(index=i,sequence=list(cand[i]),completed=int(completions[i]),
                            reward=float(rewards[i]),min_distance_to_previous=min([hd(i,j) for j in reps[:reps.index(i)]] or [1.])) for i in reps]
                    pair=[hd(int(i),int(j)) for ai,i in enumerate(top) for j in top[ai+1:]]
                    w1_idx=int(np.flatnonzero((VOCAB==WEIGHTS[1]).all(1))[0])
                    w1=next(i for i,q in enumerate(cand) if q==(w1_idx,)*H)
                    rows.append(dict(seed=seed,step=step,candidates=len(cand),best=best,best_seq=list(cand[best]),
                        best_completed=max_completed,best_reward=max_completion_reward,
                        w1_completed=int(completions[w1]),w1_reward=float(rewards[w1]),
                        top_within_1_task=int(len(top)),mode_counts_by_reward_gap={k:len(v) for k,v in mode_data.items()},
                        mode_representatives=mode_data,
                        top_pairwise_hamming_mean=float(np.mean(pair)) if pair else 0.,
                        top_pairwise_hamming_max=float(max(pair)) if pair else 0.,
                        top_plan_seqs=[list(cand[i]) for i in top],top_scores=[results[i] for i in top],
                        route_hamming_to_best=[hd(i,best) for i in range(len(cand))]))
                obs,*_=env.step(action(obs,g,'track_sticky',f))
    finally:env.close()
    out={'version':dest.name,'source':__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),
         'scenario':config_path.name+'; six-step policy chunks',
         'config_path':str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),'config_sha256':conf_hash,'seeds':[SEEDS.start,SEEDS.stop],'candidate_sequences_per_state':NSEQ,'horizon':H,
         'candidate_vocabulary':args.vocab+'; sequence = 6 policy IDs; symmetric mode includes mirrored feasible route permutations; all variants use 96 candidates with constant anchors and random full sequences','policy_count':len(VOCAB),'weights':VOCAB.tolist(),
         'high_quality':'within one completion of max; mode counts also require reward within 0/1/2/4 reward units of best reward among max-completion candidates; separated by route Hamming >= 0.10','mirror_permutation':MIRROR.tolist() if args.vocab=='symmetric' else None,
         'rollin':'W0 track_sticky', 'rows':rows,
         'seconds':time.perf_counter()-start}
    dest.mkdir(parents=True,exist_ok=False);atomic_json(dest/'pilot.json',out)
    vals=[r['mode_counts_by_reward_gap']['2.0'] for r in rows]
    print('states',len(rows),'avg_high_modes_reward_gap2',float(np.mean(vals)),'states_multi',sum(v>=2 for v in vals),'mean_best_minus_w1',float(np.mean([r['best_completed']-r['w1_completed'] for r in rows])),'seconds',out['seconds'])

def torch_threads():
    import torch;torch.set_num_threads(1)

if __name__=='__main__':main()








