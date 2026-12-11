"""Local CPU short test of original joint DiffusionSAC on the small queue scene."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from stable_baselines3.common.logger import configure
from algos.diffusion_sac_agent import DiffusionSACAgent
from algos.diffusion_sac_policy import DiffusionSACPolicy
from algos.queued_features import QueuedFeaturesExtractor
from algos.behavior_cloning import pretrain_actor
from algos.hotspot_shared_motion import geometry_from_config
from algos.hotspot_controllers import HotspotFollower
from core.queued_sfc_env import QueuedSFCEnv, ledger_hash
from core.mobile_hotspot_env import HotspotDynamics
from scripts.screen_queued_scenario import load_protocol, arrival_reference, policy_action, run_policy, comparison
from scripts.training_validation import preserve_training_state, validation_score
from scripts.train_hotspot_short import save


def make_env(cfg, speed=0.):
    return QueuedSFCEnv(cfg, HotspotDynamics(speed_m_s=speed))


def make_model(cfg,p):
    return DiffusionSACAgent(DiffusionSACPolicy,make_env(cfg,p['speed_m_s']),
        seed=p['training_seed'],device='cpu',learning_rate=p['learning_rate'],
        buffer_size=8000,batch_size=32,learning_starts=p['warmup'],train_freq=4,gradient_steps=1,
        categorical_q_coef=.01,categorical_bc_coef=1.,mobility_bc_coef=4.,
        categorical_entropy_coef=.001,categorical_bc_batch_size=32,qne_k_samples=2,
        policy_kwargs=dict(net_arch=[128,128],T=5,core_features_dim=128,
            features_extractor_class=QueuedFeaturesExtractor,
            features_extractor_kwargs=dict(features_dim=128,n_uavs=cfg['NUM_UAVS'],
                m_candidates=cfg['M'],grid_res=cfg['GRID_RES']),
            n_uavs=cfg['NUM_UAVS'],m_candidates=cfg['M'],decision_tasks=cfg['K'],
            hybrid_categorical_placement=True,relational_placement=True,placement_prior_scale=0.,
            beta_schedule='cosine',prediction_type='sample',clip_denoised=2.5,
            share_features_extractor=False,canonical_categorical_critic=True,
            mobility_scale_x=cfg['UAV_MAX_SPEED']/cfg['GROUND_WIDTH'],
            mobility_scale_y=cfg['UAV_MAX_SPEED']/cfg['GROUND_HEIGHT'],
            mobility_dynamics=dict(max_speed=cfg['UAV_MAX_SPEED'],acceleration=(5.,5.),
                dt=cfg['DT_FLY'],min_safe_distance=cfg['UAV_MIN_SAFE_DISTANCE'],
                battery_capacity=cfg['BATTERY_CAPACITY'],env_mask=cfg['APPLY_MOBILITY_MASK_IN_ENV'])))


def executed_teacher_action(action, selected_ues, info, n, k_tasks, length):
    if selected_ues and 'detailed_mappings' not in info:
        raise RuntimeError('Teacher stopped before executed mappings were recorded')
    target=action.copy();changed=0
    logits=target[2*n:].reshape(k_tasks,length,n)
    for k,ue in enumerate(selected_ues):
        for l,u in enumerate(info.get('detailed_mappings',{}).get(ue,[])):
            changed+=int(np.argmax(logits[k,l])!=u)
            logits[k,l,:]=-1.;logits[k,l,u]=1.
    return target,changed


def teacher_data(cfg,p,out):
    env=make_env(cfg,p['speed_m_s'])
    env.config['RECORD_DEPLOYMENT']=True
    observations,actions,records=[],[],[]
    branches=0;canonicalized=0;started=time.perf_counter()
    try:
        for seed in range(p['teacher_seed'],p['teacher_seed']+p['teacher_episodes']):
            obs,_=env.reset(seed=seed)
            follower=HotspotFollower(geometry_from_config(cfg),speed_limit=6.)
            done=False;steps=0
            while not done:
                action,cost=policy_action(env,obs,p['teacher_policy'],follower)
                observations.append({k:v.copy() for k,v in obs.items()})
                selected=[ue for ue,_ in env.current_cand_tasks[:env.K]]
                branches+=cost
                obs,_,terminated,truncated,info=env.step(action)
                # Distill the mapping actually executed after capacity fallback,
                # not raw scores whose top UAV may have been infeasible.
                target,changed=executed_teacher_action(action,selected,info,env.N,env.K,env.L)
                canonicalized+=changed
                actions.append(target)
                done=terminated or truncated;steps+=1
            records.append(dict(seed=seed,steps=steps,arrivals_sha256=ledger_hash(env.episode_arrivals)))
            print('teacher',seed,'states',len(actions),flush=True)
    finally:env.close()
    arrays={k:np.stack([o[k] for o in observations]) for k in observations[0]}
    actions=np.asarray(actions,dtype=np.float32)
    np.savez_compressed(out/'teacher_dataset.npz',**arrays,actions=actions)
    cost=dict(training_only=True,states=len(actions),counterfactual_env_steps=branches,
              elapsed_seconds=time.perf_counter()-started,executed_mapping_labels=True,
              labels_changed_by_capacity_fallback=canonicalized,episodes=records)
    save(out/'teacher_cost.json',cost)
    return observations,actions,cost


def audit_teacher_fit(model,observations,actions,cfg):
    valid_count=correct=whole=active_states=0;losses=[];mobility_errors=[]
    with preserve_training_state(model),torch.no_grad():
        model.policy.set_training_mode(False);torch.manual_seed(18100000)
        for start in range(0,len(actions),32):
            batch={k:torch.as_tensor(np.stack([o[k] for o in observations[start:start+32]]),
                    device=model.device,dtype=torch.float32) for k in observations[0]}
            target=torch.as_tensor(actions[start:start+32],device=model.device)
            valid=batch['placement_context'].reshape(-1,cfg['K'],cfg['MAX_VNF_LEN'],cfg['NUM_UAVS']+1)[...,-1]>.5
            predicted=model.actor.sample_placement(batch,mobility_action=target[:,:2*cfg['NUM_UAVS']],
                deterministic=True,straight_through=False)[0]
            a=predicted.reshape(-1,cfg['K'],cfg['MAX_VNF_LEN'],cfg['NUM_UAVS']).argmax(-1)
            b=target[:,2*cfg['NUM_UAVS']:].reshape_as(predicted.reshape(-1,cfg['K'],cfg['MAX_VNF_LEN'],cfg['NUM_UAVS'])).argmax(-1)
            correct+=int(((a==b)&valid).sum());valid_count+=int(valid.sum())
            active=valid.flatten(1).any(1)
            whole+=int((((a==b)|~valid).flatten(1).all(1)&active).sum());active_states+=int(active.sum())
            losses.append(float(model.actor.placement_bc_loss(batch,target)))
            full=model.actor(batch,deterministic=True)
            mobility_errors.append(float((full[:,:2*cfg['NUM_UAVS']]-target[:,:2*cfg['NUM_UAVS']]).square().mean()))
    return dict(training_states_only=True,free_decode_conditioned_on_expert_motion=True,
        valid_vnf_accuracy=correct/max(1,valid_count),whole_deployment_accuracy=whole/max(1,active_states),
        teacher_forced_ce=float(np.mean(losses)),sampled_mobility_mse=float(np.mean(mobility_errors)))


def evaluate(model,cfg,speed,seeds,refs):
    env=make_env(cfg,speed);rows=[];started=time.perf_counter()
    with preserve_training_state(model):
        model.policy.set_training_mode(False)
        try:
            for seed in seeds:
                obs,_=env.reset(seed=seed)
                # DDIM retains a sampled initial latent even with deterministic=True.
                torch.manual_seed(18000000 + seed)
                row=dict(seed=seed,completed=0,timeout=0,dropped=0,crash_failed=0,
                    full_horizon_available=len(refs[seed]),inference_seed=18000000+seed,reward=0.,energy=0.,latency_sum=0.,steps=0)
                done=False
                while not done:
                    action,_=model.predict(obs,deterministic=True)
                    obs,reward,terminated,truncated,info=env.step(action)
                    done=terminated or truncated
                    for key,field in [('completed','completed_count'),('timeout','timeout_count'),
                                      ('dropped','dropped_count'),('crash_failed','crash_failed_count')]:
                        row[key]+=int(info.get(field,0))
                    row['reward']+=reward;row['energy']+=info.get('total_energy_J',0.)
                    row['latency_sum']+=info.get('completed_count',0)*info.get('avg_latency',0.)
                    row['steps']+=1
                actual=env.episode_arrivals
                assert actual==refs[seed][:len(actual)]
                assert row['completed']+row['timeout']+row['dropped']+row['crash_failed']==len(actual)
                row['arrivals_sha256']=ledger_hash(actual)
                row['crashed']=any(u.is_crashed for u in env.uavs)
                rows.append(row)
        finally:env.close()
    sums={k:sum(r[k] for r in rows) for k in ['completed','timeout','dropped','crash_failed',
        'full_horizon_available','reward','energy','latency_sum','steps']}
    return dict(name='joint_diffusion_sac_small_queue',learned=True,learned_mobility=True,
        online_simulator_diagnostic=False,inference_uses_simulator=False,
        success_rate_pct=100*sums['completed']/max(1,sums['full_horizon_available']),
        mean_episode_reward=sums['reward']/len(rows),
        crash_episode_rate_pct=100*sum(r['crashed'] for r in rows)/len(rows),
        mean_episode_steps=sums['steps']/len(rows),
        energy_j_per_executed_step=sums['energy']/max(1,sums['steps']),
        mean_completed_latency_s=sums['latency_sum']/max(1,sums['completed']),
        elapsed_seconds=time.perf_counter()-started,totals=sums,episodes=rows)


def cohort(model,cfg,p,seeds,out):
    refs={s:arrival_reference(cfg,s) for s in seeds}
    learned=evaluate(model,cfg,p['speed_m_s'],seeds,refs)
    policies=[learned]
    result=dict(seeds=seeds,policies=policies)
    for name in p['baselines']:
        policies.append(run_policy(cfg,p['speed_m_s'],name,seeds,refs))
        save(out/'confirmation.json',result)
    strongest=max(policies[1:],key=lambda x:x['success_rate_pct'])
    result['comparison']=comparison(learned,strongest)
    result['checks']=dict(completion=learned['success_rate_pct']-strongest['success_rate_pct']>=.5,
        crash=learned['crash_episode_rate_pct']<=5.,reward=learned['mean_episode_reward']>=strongest['mean_episode_reward'])
    result['passes_this_cohort']=all(result['checks'].values())
    save(out/'confirmation.json',result)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',default='conf/scenarios/queued_short_training_v1.json')
    ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args();p=json.loads((ROOT/args.protocol).read_text(encoding='utf8'))
    if not args.smoke and p['status'] != 'approved_after_scenario_selection':
        ap.error('Scenario evidence gate has not passed; protocol is prepared only')
    _,cfg=load_protocol(p['scenario_protocol'])
    cfg.update(p['env_overrides'])
    if args.smoke:
        p.update(teacher_episodes=1,teacher_policy='selector_track6',bc_steps=2,
                 warmup=0,checkpoints=[0,8],validation_seeds=[745000,745000],
                 confirmation_seeds=[745001,745001],baselines=['track6_r0'])
    torch.set_num_threads(2)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    save(out/'protocol.json',p);save(out/'environment.json',cfg)
    sources=['core/queued_sfc_env.py','algos/queued_features.py','scripts/train_queued_short.py',
             'scripts/screen_queued_scenario.py','algos/diffusion_sac_agent.py',
             'algos/diffusion_sac_policy.py','algos/diffusion_policy_actor.py',
             'algos/diffusion_policy_critic.py','algos/diffusion_extractor.py',
             'algos/behavior_cloning.py','core/sfc_env.py','core/execution.py']
    status=dict(status='teacher',run_id=out.name,smoke=args.smoke,started=datetime.now(timezone.utc).isoformat(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources},checkpoints=[])
    save(out/'status.json',status);started=time.perf_counter();model=None
    try:
        observations,actions,cost=teacher_data(cfg,p,out)
        status.update(status='bc',teacher_cost=cost);save(out/'status.json',status)
        model=make_model(cfg,p);model.set_logger(configure(str(out/'training'),['csv']))
        model.set_expert_data(observations,actions)
        status['bc']=pretrain_actor(model,observations,actions,gradient_steps=p['bc_steps'],
            batch_size=32,learning_rate=p['learning_rate'],mobility_dims=2*cfg['NUM_UAVS'],
            mobility_weight=4.,seed=p['training_seed'])
        status['bc_elapsed_seconds']=time.perf_counter()-started-cost['elapsed_seconds']
        status['teacher_fit_after_bc']=audit_teacher_fit(model,observations,actions,cfg)
        save(out/'teacher_fit_after_bc.json',status['teacher_fit_after_bc'])
        v_seeds=list(range(p['validation_seeds'][0],p['validation_seeds'][1]+1))
        refs={s:arrival_reference(cfg,s) for s in v_seeds}
        model.set_random_seed(p['online_seed']);previous=0;best=None
        for step in p['checkpoints']:
            if step>previous:
                status.update(status='online',target_step=step);save(out/'status.json',status)
                before=time.perf_counter()
                model.learn(total_timesteps=step-previous,reset_num_timesteps=(previous==0),log_interval=10)
                status.setdefault('online_segments',[]).append(dict(start=previous,end=step,
                    actual_steps=model.num_timesteps,updates=model._n_updates,elapsed_seconds=time.perf_counter()-before))
            path=out/f'checkpoint_{step}.zip';model.save(path)
            status['status']='validation';save(out/'status.json',status)
            metrics=evaluate(model,cfg,p['speed_m_s'],v_seeds,refs)
            record=dict(step=step,actual_num_timesteps=model.num_timesteps,updates=model._n_updates,
                path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metrics=metrics)
            status['checkpoints'].append(record)
            if best is None or validation_score(metrics)>validation_score(best['metrics']):best=record
            save(out/'status.json',status)
            print('checkpoint',step,'completion',metrics['success_rate_pct'],'crash',metrics['crash_episode_rate_pct'],flush=True)
            previous=step
        selection=dict(checkpoint=best['path'],sha256=best['sha256'],before_confirmation=True,
                       validation_metrics=best['metrics'])
        save(out/'selection.json',selection)
        model.get_env().close();model=DiffusionSACAgent.load(out/best['path'],device='cpu')
        status['status']='confirmation';save(out/'status.json',status)
        seeds=list(range(p['confirmation_seeds'][0],p['confirmation_seeds'][1]+1))
        result=cohort(model,cfg,p,seeds,out)
        status.update(status='complete',selected_checkpoint=best['path'],passes_this_cohort=result['passes_this_cohort'],
            elapsed_seconds=time.perf_counter()-started,finished=datetime.now(timezone.utc).isoformat(),
            final_test_and_training_seed_replicates_still_required=True)
        save(out/'status.json',status)
        print('COMPLETE',status['passes_this_cohort'],status['elapsed_seconds'],flush=True)
    except BaseException as error:
        status.update(status='failed',error=repr(error),elapsed_seconds=time.perf_counter()-started)
        save(out/'status.json',status);raise
    finally:
        if model is not None and model.get_env() is not None:model.get_env().close()


if __name__=='__main__':main()
