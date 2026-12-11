"""Auditable local short run: original DiffusionSAC placement head, shared motion."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from stable_baselines3.common.logger import configure
from algos.diffusion_sac_agent import DiffusionSACAgent
from algos.diffusion_extractor import SFCFeaturesExtractor
from algos.behavior_cloning import pretrain_actor
from algos.hotspot_shared_motion import SharedFollowerEnv, SharedMotionPolicy, geometry_from_config
from algos.hotspot_controllers import predicted_observation
from algos.placement_candidates import placement_candidates
from core.mobile_hotspot_env import MobileHotspotSFCEnv, HotspotDynamics
from scripts.screen_hotspot_scenario import arrival_reference, task_fingerprint, run_policy, comparison
from scripts.training_validation import preserve_training_state, validation_score
from test.cpu_model_eval import load_env_config


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=lambda v: sorted(v) if isinstance(v, set) else v.item() if isinstance(v, np.generic) else v.tolist() if isinstance(v, np.ndarray) else str(v)) + '\n', encoding='utf-8')
    temporary.replace(path)


def make_env(cfg, speed=1.):
    return SharedFollowerEnv(MobileHotspotSFCEnv(config=cfg,
        dynamics=HotspotDynamics(speed_m_s=speed)), geometry_from_config(cfg))


def make_model(cfg, protocol):
    p = protocol
    return DiffusionSACAgent(SharedMotionPolicy, make_env(cfg, p['hotspot_speed_m_s']),
        seed=p['training_seed'], device='cpu', learning_rate=p['learning_rate'],
        buffer_size=p['buffer_size'], batch_size=p['batch_size'], learning_starts=p['learning_starts'],
        train_freq=p['train_freq'], gradient_steps=p['gradient_steps'],
        categorical_q_coef=p['categorical_q_coef'], categorical_bc_coef=p['categorical_bc_coef'],
        categorical_entropy_coef=p['categorical_entropy_coef'], categorical_bc_batch_size=p['batch_size'],
        mobility_bc_coef=0., qne_k_samples=p['qne_k_samples'],
        policy_kwargs=dict(net_arch=p['network'], T=p['T'], core_features_dim=p['features_dim'],
            features_extractor_class=SFCFeaturesExtractor,
            features_extractor_kwargs=dict(features_dim=p['features_dim'], n_uavs=cfg['NUM_UAVS'],
                m_candidates=cfg['M'], grid_res=cfg['GRID_RES']),
            n_uavs=cfg['NUM_UAVS'], m_candidates=cfg['M'], decision_tasks=cfg['K'],
            hybrid_categorical_placement=True, relational_placement=True,
            placement_prior_scale=p['placement_prior_scale'], beta_schedule=p['beta_schedule'],
            clip_denoised=2.5, prediction_type=p['prediction_type'],
            share_features_extractor=False, canonical_categorical_critic=True))


def teacher_data(cfg, protocol, directory):
    env = make_env(cfg, protocol['hotspot_speed_m_s'])
    observations, actions, records = [], [], []
    started = time.perf_counter()
    branches = 0
    try:
        for seed in range(protocol['teacher_seed_start'], protocol['teacher_seed_start'] + protocol['teacher_episodes']):
            obs, _ = env.reset(seed=seed)
            done = False
            choices = []
            while not done:
                proposals = placement_candidates(predicted_observation(obs, obs['shared_mobility'], env.geometry), env.geometry)
                proposals[:, :2*env.geometry.n_uavs] = obs['shared_mobility']
                scores = []
                for action in proposals:
                    branch = copy.deepcopy(env.unwrapped)
                    try:
                        _, reward, _, _, info = branch.step(action)
                        scores.append((float(reward), int(info.get('completed_count', 0)), -float(info.get('total_energy_J', 0))))
                        branches += 1
                    finally:
                        branch.close()
                index = max(range(len(proposals)), key=lambda i: scores[i])
                observations.append({k: v.copy() for k, v in obs.items()})
                actions.append(proposals[index].copy())
                choices.append(index)
                obs, _, terminated, truncated, _ = env.step(proposals[index])
                done = terminated or truncated
            records.append(dict(seed=seed, steps=len(choices), proposal_choices=choices))
            print('teacher', seed, 'states', len(observations), flush=True)
    finally:
        env.close()
    arrays = {k: np.stack([o[k] for o in observations]) for k in observations[0]}
    np.savez_compressed(directory/'teacher_dataset.npz', **arrays, actions=np.asarray(actions))
    result = dict(training_only=True, states=len(actions), counterfactual_env_steps=branches,
        elapsed_seconds=time.perf_counter()-started, episodes=records)
    save(directory/'teacher_cost.json', result)
    return observations, np.asarray(actions, dtype=np.float32), result


def evaluate_model(model, cfg, speed, seeds, references):
    env = make_env(cfg, speed)
    started = time.perf_counter()
    rows = []
    with preserve_training_state(model):
        model.policy.set_training_mode(False)
        try:
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                row = dict(seed=seed, completed=0, full_horizon_available=sum(r['available'] for r in references[seed]),
                    reward=0., energy=0., latency_sum=0., steps=0)
                done = False
                while not done:
                    assert task_fingerprint(env.unwrapped) == references[seed][row['steps']]['fingerprint']
                    action, _ = model.predict(obs, deterministic=True)
                    np.testing.assert_allclose(action[:2*cfg['NUM_UAVS']], obs['shared_mobility'], atol=1e-6)
                    obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    completed = int(info.get('completed_count', 0))
                    row['completed'] += completed
                    row['reward'] += float(reward)
                    row['energy'] += float(info.get('total_energy_J', 0))
                    row['latency_sum'] += completed * float(info.get('avg_latency', 0))
                    row['steps'] += 1
                row['crashed'] = bool(any(u.is_crashed for u in env.unwrapped.uavs))
                rows.append(row)
        finally:
            env.close()
    sums = {k: sum(r[k] for r in rows) for k in ['completed','full_horizon_available','reward','energy','latency_sum','steps']}
    return dict(name='diffusion_placement_shared_track6', learned=True, learned_mobility=False,
        online_simulator_diagnostic=False, inference_uses_simulator=False, episodes=rows, totals=sums,
        success_rate_pct=100*sums['completed']/sums['full_horizon_available'],
        crash_episode_rate_pct=100*sum(r['crashed'] for r in rows)/len(rows),
        mean_episode_reward=sums['reward']/len(rows), mean_episode_steps=sums['steps']/len(rows),
        energy_j_per_executed_step=sums['energy']/max(1,sums['steps']),
        mean_completed_latency_s=sums['latency_sum']/max(1,sums['completed']),
        elapsed_seconds=time.perf_counter()-started)


def cohort(model, cfg, protocol, seeds, directory, label, include_static=False):
    refs = {s: arrival_reference(cfg, s) for s in seeds}
    result = dict(seeds=seeds, scenarios=[])
    save(directory/(label+'.json'), result)
    for speed in ([1., 0.] if include_static else [1.]):
        record = dict(speed_m_s=speed, policies={})
        result['scenarios'].append(record)
        record['policies']['learned'] = evaluate_model(model, cfg, speed, seeds, refs)
        for name in protocol['baselines']:
            record['policies'][name] = run_policy(cfg, speed, name, seeds, refs)
            save(directory/(label+'.json'), result)
        name = max(protocol['baselines'], key=lambda n: record['policies'][n]['success_rate_pct'])
        learned, baseline = record['policies']['learned'], record['policies'][name]
        record['comparison'] = comparison(learned, baseline)
        checks = dict(completion=learned['success_rate_pct']-baseline['success_rate_pct'] >= .5,
            crash=learned['crash_episode_rate_pct']<=5, reward=learned['mean_episode_reward']>=baseline['mean_episode_reward'])
        record.update(checks=checks, passes_this_cohort=all(checks.values()))
        save(directory/(label+'.json'), result)
        print(label, 'speed', speed, 'learned', learned['success_rate_pct'], 'best', name,
              baseline['success_rate_pct'], 'checks', checks, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='conf/scenarios/hotspot_short_training_v1.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    protocol = json.loads((ROOT/args.protocol).read_text(encoding='utf-8'))
    if args.smoke:
        protocol.update(teacher_episodes=1, bc_steps=2, total_timesteps=8, learning_starts=0,
            checkpoint_steps=[0,8], validation_seeds=[739000,739000], confirmation_seeds=[739001,739001],
            baselines=['track6_r0'])
    torch.set_num_threads(protocol['torch_threads'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    cfg = load_env_config(str(ROOT/protocol['reference_config']))
    cfg['K'] = protocol['k']
    save(output/'protocol.json', protocol)
    save(output/'environment.json', cfg)
    sources = ['algos/hotspot_shared_motion.py','scripts/train_hotspot_short.py',
        'algos/diffusion_sac_agent.py','algos/diffusion_policy_actor.py','algos/diffusion_sac_policy.py',
        'algos/behavior_cloning.py','algos/diffusion_policy_critic.py','algos/diffusion_extractor.py',
        'core/mobile_hotspot_env.py','core/sfc_env.py','algos/hotspot_controllers.py','algos/placement_candidates.py']
    status = dict(status='teacher', started=datetime.now(timezone.utc).isoformat(),
        run_id=output.name, smoke=args.smoke, source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources},
        versions=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__), checkpoints=[])
    save(output/'status.json', status)
    started = time.perf_counter()
    model = None
    try:
        obs, actions, costs = teacher_data(cfg, protocol, output)
        status.update(status='behavior_cloning',teacher_cost=costs)
        save(output/'status.json', status)
        model = make_model(cfg, protocol)
        model.set_logger(configure(str(output/'training_log'), ['csv']))
        model.set_expert_data(obs, actions)
        bc_start=time.perf_counter()
        status['bc'] = pretrain_actor(model,obs,actions,gradient_steps=protocol['bc_steps'],
            batch_size=protocol['batch_size'],learning_rate=protocol['learning_rate'],
            mobility_dims=cfg['NUM_UAVS']*2,mobility_weight=0.,seed=protocol['training_seed'])
        status['bc']['elapsed_seconds']=time.perf_counter()-bc_start
        validation_seeds = list(range(protocol['validation_seeds'][0],protocol['validation_seeds'][1]+1))
        references = {s:arrival_reference(cfg,s) for s in validation_seeds}
        best = None
        previous = 0
        for step in protocol['checkpoint_steps']:
            if step > previous:
                status.update(status='online_training', target_steps=step)
                save(output/'status.json',status)
                if previous == 0:
                    model.get_env().seed(protocol['online_seed'])
                train_start=time.perf_counter()
                model.learn(total_timesteps=step-previous, reset_num_timesteps=(previous==0), log_interval=10)
                status.setdefault('online_segments',[]).append(dict(start=previous,end=step,
                    actual_steps=model.num_timesteps,elapsed_seconds=time.perf_counter()-train_start))
            model.save(output/('checkpoint_'+str(step)))
            status['status']='validation'
            save(output/'status.json',status)
            metrics=evaluate_model(model,cfg,protocol['hotspot_speed_m_s'],validation_seeds,references)
            path=output/('checkpoint_'+str(step)+'.zip')
            record=dict(step=step,actual_num_timesteps=model.num_timesteps,updates=model._n_updates,
                path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metrics=metrics)
            status['checkpoints'].append(record)
            if best is None or validation_score(metrics)>validation_score(best['metrics']):
                best=record
            status['selected_checkpoint']=best['path']
            save(output/'status.json',status)
            print('checkpoint',step,'completion',metrics['success_rate_pct'],'bc',status['bc'],flush=True)
            previous=step
        selection=dict(checkpoint=best['path'],sha256=best['sha256'],selection='validation only',
            before_confirmation=True,validation_metrics=best['metrics'])
        save(output/'selection.json',selection)
        model.get_env().close()
        model=DiffusionSACAgent.load(output/best['path'],device='cpu')
        status['status']='validation_baselines'
        save(output/'status.json',status)
        cohort(model,cfg,protocol,validation_seeds,output,'validation_comparison')
        status['status']='confirmation'
        save(output/'status.json',status)
        seeds=list(range(protocol['confirmation_seeds'][0],protocol['confirmation_seeds'][1]+1))
        result=cohort(model,cfg,protocol,seeds,output,'confirmation',include_static=not args.smoke)
        status.update(status='complete',elapsed_seconds=time.perf_counter()-started,
            passes_mobile_confirmation=result['scenarios'][0]['passes_this_cohort'],
            independent_training_replicates_and_final_test_still_required=True,
            finished=datetime.now(timezone.utc).isoformat())
        save(output/'status.json',status)
        print('COMPLETE',json.dumps({k:status[k] for k in ['selected_checkpoint','elapsed_seconds','passes_mobile_confirmation']}),flush=True)
    except BaseException as error:
        status.update(status='failed',error=repr(error),elapsed_seconds=time.perf_counter()-started)
        save(output/'status.json',status)
        raise
    finally:
        if model is not None and model.get_env() is not None:
            model.get_env().close()


if __name__=='__main__':
    main()
