"""Reproducible local scenario screening; no training and no learned-policy claims."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from algos.placement_candidates import CandidateGeometry
from algos.hotspot_controllers import HotspotFollower, controlled_placement_candidates
from core.mobile_hotspot_env import MobileHotspotSFCEnv, HotspotDynamics
from test.cpu_model_eval import load_env_config


def task_fingerprint(env):
    workload = [(ue.node_id, int(ue.nodetype),
                 [(float(s.arrival_time), float(s.deadline),
                   [(v.vnf_type, int(v.data_in), int(v.data_out), float(v.required_cycles))
                    for v in s.vnf_chain]) for s in ue.task_buffer]) for ue in env.ues]
    return hashlib.sha256(json.dumps(workload, separators=(',', ':')).encode()).hexdigest()


def arrival_reference(cfg, seed):
    env = MobileHotspotSFCEnv(config=cfg, dynamics=HotspotDynamics(speed_m_s=0))
    try:
        env.reset(seed=seed)
        rows = []
        for _ in range(cfg['MAX_STEPS']):
            rows.append(dict(available=sum(len(u.task_buffer) for u in env.ues),
                             fingerprint=task_fingerprint(env)))
            for ue in env.ues:
                ue.task_buffer.clear()
            env.current_time += env.time_slot
            env._update_state()
        return rows
    finally:
        env.close()


def run_policy(cfg, speed, name, seeds, references):
    geometry = CandidateGeometry(n_uavs=cfg['NUM_UAVS'],m_candidates=cfg['M'],decision_tasks=cfg['K'],
                 max_vnf_len=cfg['MAX_VNF_LEN'],grid_res=cfg['GRID_RES'],cpu_hz=cfg['UAV_CPU_FREQ'],
                 slot_duration=cfg['TIME_SLOT_DURATION'],dt_fly=cfg['DT_FLY'],max_speed=cfg['UAV_MAX_SPEED'],
                 ground_width=cfg['GROUND_WIDTH'],ground_height=cfg['GROUND_HEIGHT'])
    selector = name.startswith('selector_')
    motion = name.split('_')[1] if selector else name.split('_')[0]
    recipe = 0 if selector else int(name.rsplit('r',1)[1])
    if motion not in ['stationary','track6','track12'] or not 0 <= recipe < 8:
        raise ValueError('Unknown policy: ' + name)
    started = time.perf_counter()
    env = MobileHotspotSFCEnv(config=cfg,dynamics=HotspotDynamics(speed_m_s=speed))
    episodes = []
    trajectory = None
    branch_steps = 0
    try:
        for episode_index, seed in enumerate(seeds):
            obs,_ = env.reset(seed=seed)
            follower = None if motion == 'stationary' else HotspotFollower(geometry,speed_limit=float(motion[5:]))
            row = dict(seed=seed,available=0,full_horizon_available=sum(x['available'] for x in references[seed]),
                       completed=0,picked=0,unpicked=0,timeout=0,dropped=0,steps=0,reward=0.,energy=0.,
                       latency_sum=0.,fleet_distance_m=0.,ue_distance_m=0.,collision_penalty=0.)
            path = dict(uav_positions=[],ue_positions=[],hotspot_centers=[])
            done = False
            while not done:
                step = row['steps']
                if task_fingerprint(env) != references[seed][step]['fingerprint']:
                    raise AssertionError('Exogenous task streams differ: ' + str((speed,name,seed,step)))
                before = np.array([u.loc for u in env.uavs],dtype=float)
                if episode_index == 0:
                    path['uav_positions'].append(before.tolist())
                    path['ue_positions'].append([u.loc.tolist() for u in env.ues])
                    path['hotspot_centers'].append(env.hotspot_centers.tolist())
                proposals = controlled_placement_candidates(obs,geometry,follower)
                index = recipe
                if selector:
                    scores=[]
                    for action in proposals:
                        branch=copy.deepcopy(env)
                        try:
                            _,reward,_,_,info=branch.step(action)
                            scores.append((float(reward),int(info.get('completed_count',0)),-float(info.get('total_energy_J',0))))
                            branch_steps+=1
                        finally:
                            branch.close()
                    index=max(range(len(scores)),key=lambda i:scores[i])
                obs,reward,terminated,truncated,info=env.step(proposals[index])
                done=terminated or truncated
                row['available']+=int(info.get('total_available',0))
                row['completed']+=int(info.get('completed_count',0))
                row['picked']+=int(info.get('actually_picked',0))
                row['unpicked']+=int(info.get('unpicked_count',0))
                row['timeout']+=int(info.get('timeout_count',0))
                row['dropped']+=int(info.get('dropped_count',0))
                row['reward']+=float(reward)
                row['energy']+=float(info.get('total_energy_J',0))
                row['latency_sum']+=float(info.get('avg_latency',0))*int(info.get('completed_count',0))
                row['collision_penalty']+=float(info.get('r_collision',0))
                row['fleet_distance_m']+=float(np.linalg.norm(np.array([u.loc for u in env.uavs])-before,axis=1).sum())
                row['ue_distance_m']+=float(info.get('mean_ue_slot_displacement_m',0))
                row['steps']+=1
            row['crashed']=bool(any(u.is_crashed for u in env.uavs))
            row['success_rate_pct']=100*row['completed']/max(1,row['full_horizon_available'])
            episodes.append(row)
            if episode_index==0:
                path['uav_positions'].append([u.loc.tolist() for u in env.uavs])
                path['ue_positions'].append([u.loc.tolist() for u in env.ues])
                path['hotspot_centers'].append(env.hotspot_centers.tolist())
                trajectory=dict(seed=seed,**path)
    finally:
        env.close()
    sums={key:sum(e[key] for e in episodes) for key in ['available','full_horizon_available','completed','steps','reward','energy','latency_sum','fleet_distance_m','ue_distance_m','picked','unpicked','timeout','dropped','collision_penalty']}
    return dict(name=name,learned=False,online_simulator_diagnostic=selector,
                success_rate_pct=100*sums['completed']/max(1,sums['full_horizon_available']),
                observed_success_rate_pct=100*sums['completed']/max(1,sums['available']),
                crash_episode_rate_pct=100*sum(e['crashed'] for e in episodes)/len(episodes),
                mean_episode_reward=sums['reward']/len(episodes),energy_j_per_executed_step=sums['energy']/max(1,sums['steps']),
                mean_episode_steps=sums['steps']/len(episodes),
                mean_completed_latency_s=sums['latency_sum']/max(1,sums['completed']),
                mean_fleet_travel_m_per_episode=sums['fleet_distance_m']/len(episodes),
                mean_ue_slot_displacement_m=sums['ue_distance_m']/max(1,sums['steps']),
                elapsed_seconds=time.perf_counter()-started,counterfactual_env_steps=branch_steps,
                totals=sums,episodes=episodes,example_trajectory=trajectory)


def comparison(policy,baseline):
    if [e['seed'] for e in policy['episodes']] != [e['seed'] for e in baseline['episodes']]:
        raise AssertionError('Paired seeds differ')
    a=np.array([e['completed'] for e in policy['episodes']])
    b=np.array([e['completed'] for e in baseline['episodes']])
    arrivals=np.array([e['full_horizon_available'] for e in policy['episodes']])
    rng=np.random.default_rng(772121)
    indices=rng.integers(0,len(a),size=(4000,len(a)))
    differences=100*(a[indices]-b[indices]).sum(axis=1)/arrivals[indices].sum(axis=1)
    return dict(baseline=baseline['name'],completion_gain_pp=policy['success_rate_pct']-baseline['success_rate_pct'],
                paired_episode_bootstrap95_pp=np.quantile(differences,[.025,.975]).tolist(),
                mean_episode_reward_gain=policy['mean_episode_reward']-baseline['mean_episode_reward'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(ROOT/'experiments/server_20261021/scorer_final_release/fixed_env_config.yaml'))
    parser.add_argument('--k',type=int,default=12)
    parser.add_argument('--speeds',type=float,nargs='+',default=[0,.5,1.,1.5])
    parser.add_argument('--episodes',type=int,default=6)
    parser.add_argument('--seed',type=int,default=732000)
    parser.add_argument('--policies',nargs='+',default=['stationary_r'+str(i) for i in range(8)]+['track6_r0','track12_r0','selector_stationary','selector_track12'])
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.episodes<1 or args.k<1:
        parser.error('Episode count and K must be positive')
    cfg=load_env_config(args.config)
    cfg['K']=args.k
    if cfg['M']<args.k:
        parser.error('M must cover K')
    seeds=list(range(args.seed,args.seed+args.episodes))
    references={seed:arrival_reference(cfg,seed) for seed in seeds}
    scientific_files=['core/mobile_hotspot_env.py','algos/hotspot_controllers.py','algos/placement_candidates.py','core/sfc_env.py','scripts/screen_hotspot_scenario.py']
    result=dict(screening_only=True,training_performed=False,scenario_version=MobileHotspotSFCEnv.SCENARIO_VERSION,
                full_flat_config=cfg,seed_start=args.seed,episodes_per_policy=args.episodes,
                fixed_horizon_denominator=True,exogenous_stream_parity_checked=True,
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in scientific_files},
                config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                python_version=sys.version,scenarios=[])
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    for speed in args.speeds:
        scenario=dict(hotspot_dynamics=asdict(HotspotDynamics(speed_m_s=speed)),policies={},status='running')
        result['scenarios'].append(scenario)
        for name in args.policies:
            policy=run_policy(cfg,speed,name,seeds,references)
            scenario['policies'][name]=policy
            if 'stationary_r0' in scenario['policies']:
                policy['vs_stationary_r0']=comparison(policy,scenario['policies']['stationary_r0'])
            output.write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:sorted(x) if isinstance(x,set) else x.item())+'\n',encoding='utf-8')
            print(json.dumps(dict(speed=speed,policy=name,completion=round(policy['success_rate_pct'],4),crash=policy['crash_episode_rate_pct'],reward=round(policy['mean_episode_reward'],3))),flush=True)
        scenario['status']='complete'
    result['status']='complete'
    output.write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:sorted(x) if isinstance(x,set) else x.item())+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
