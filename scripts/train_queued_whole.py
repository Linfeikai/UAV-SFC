"""CPU-only whole-deployment ranker experiment on the frozen queue setting."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from algos.queued_whole_deployment import WholeValueNet, WholeDeploymentPolicy, whole_proposals, whole_features
from algos.hotspot_controllers import HotspotFollower, predicted_observation
from algos.hotspot_shared_motion import geometry_from_config
from core.mobile_hotspot_env import HotspotDynamics
from core.queued_sfc_env import QueuedSFCEnv, ledger_hash
from scripts.screen_queued_scenario import load_protocol, arrival_reference, run_policy, comparison
from scripts.experiment_monitor import atomic_json


def seeds(bounds):
    result = list(range(bounds[0], bounds[1]+1))
    if any(735000 <= s <= 735099 for s in result):
        raise ValueError('Final reserved seeds must not be used by this runner')
    return result


def collect(cfg, p, out, phase, episode_seeds):
    env = QueuedSFCEnv(cfg, HotspotDynamics(speed_m_s=0))
    g = geometry_from_config(cfg)
    x_rows, y_rows, offsets, records = [], [], [0], []
    started = time.perf_counter()
    branches = 0
    try:
        for episode, seed in enumerate(episode_seeds):
            obs, _ = env.reset(seed=seed)
            follower = HotspotFollower(g, speed_limit=6.)
            rollin = p['rollin_cycle'][episode % len(p['rollin_cycle'])]
            done = False
            episode_reward = 0.
            while not done:
                motion = follower(obs)
                predicted = predicted_observation(obs, motion, g)
                actions = whole_proposals(predicted, g, motion)
                features = whole_features(predicted, actions, g)
                rewards = []
                for action in actions:
                    memo = {id(env.config): env.config, id(env.observation_space): env.observation_space,
                            id(env.action_space): env.action_space, id(env.episode_arrivals): []}
                    branch = copy.deepcopy(env, memo)
                    try:
                        _, reward, _, _, info = branch.step(action)
                        rewards.append(float(reward))
                    finally:
                        branch.close()
                branches += len(actions)
                x_rows.append(features)
                y_rows.append(np.array(rewards, dtype=np.float32))
                offsets.append(offsets[-1]+len(actions))
                if rollin == 'oracle':
                    action = actions[int(np.argmax(rewards))]
                elif rollin == 'r0':
                    action = actions[0]
                else:
                    from algos.placement_candidates import placement_candidates
                    action = placement_candidates(predicted, g)[6]
                    action[:2*g.n_uavs] = motion
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                done = terminated or truncated
            records.append(dict(seed=seed, rollin=rollin, reward=episode_reward,
                                arrivals_sha256=ledger_hash(env.episode_arrivals), states=env.current_step))
            cost = dict(phase=phase, episodes=records, states=len(x_rows), candidate_rows=branches,
                        counterfactual_env_steps=branches, elapsed_seconds=time.perf_counter()-started,
                        inference_uses_simulator=False, labels_use_simulator_training_only=True)
            atomic_json(out/(phase+'_cost.json'), cost)
            print(phase, seed, 'states', len(x_rows), 'unique actions', branches,
                  'seconds', round(cost['elapsed_seconds'], 2), flush=True)
    finally:
        env.close()
    x = np.concatenate(x_rows)
    y = np.concatenate(y_rows)
    offsets = np.array(offsets, dtype=np.int64)
    np.savez_compressed(out/(phase+'_data.npz'), x=x, y=y, offsets=offsets)
    return x, y, offsets, cost


def packed(x, y, offsets, mean, scale):
    n, width, dimensions = len(offsets)-1, int(np.diff(offsets).max()), x.shape[1]
    features = torch.zeros(n, width, dimensions)
    rewards = torch.zeros(n, width)
    mask = torch.zeros(n, width, dtype=torch.bool)
    for i, (a,b) in enumerate(zip(offsets[:-1], offsets[1:])):
        features[i, :b-a] = torch.from_numpy((x[a:b]-mean)/scale)
        rewards[i, :b-a] = torch.from_numpy((y[a:b]-y[a:b].mean())/3.)
        mask[i, :b-a] = True
    return features, rewards, mask


def holdout_metrics(net, data):
    x,y,mask = data
    regrets, errors = [], []
    with torch.no_grad():
        for start in range(0, len(x), 16):
            xx,yy,mm = x[start:start+16],y[start:start+16],mask[start:start+16]
            pred = net(xx).masked_fill(~mm, -1e9)
            target_max = yy.masked_fill(~mm, -1e9).max(-1).values
            chosen = yy.gather(1, pred.argmax(-1)[:,None]).squeeze(1)
            regrets.extend(((target_max-chosen)*3.).tolist())
            errors.extend(((pred[mm]-yy[mm])**2).tolist())
    return dict(mean_reward_regret=float(np.mean(regrets)), mse=float(np.mean(errors)))


def train(data, holdout, g, p, out):
    x,y,offsets,_ = data
    hx,hy,ho,_ = holdout
    mean = x.mean(0)
    scale = np.maximum(x.std(0), .05)
    train_pack, hold_pack = packed(x,y,offsets,mean,scale), packed(hx,hy,ho,mean,scale)
    net = WholeValueNet(x.shape[1], p['hidden'])
    opt = torch.optim.AdamW(net.parameters(), lr=p['learning_rate'], weight_decay=1e-4)
    history = [dict(step=0, **holdout_metrics(net, hold_pack))]
    best = None
    rng = np.random.default_rng(p['training_seed'])
    started = time.perf_counter()
    for step in range(1, p['training_steps']+1):
        ids = rng.integers(len(train_pack[0]), size=p['batch_states'])
        xx,yy,mm = [v[ids] for v in train_pack]
        pred = net(xx)
        # Center predictions within a state: only relative action values matter.
        centered = pred - (pred*mm).sum(-1,keepdim=True)/mm.sum(-1,keepdim=True)
        temp = p['ranking_temperature']/3.
        teacher = F.softmax((yy/temp).masked_fill(~mm, -1e9), -1)
        logp = F.log_softmax((pred/temp).masked_fill(~mm, -1e9), -1)
        loss = F.kl_div(logp, teacher, reduction='batchmean') + .2*F.mse_loss(centered[mm], yy[mm])
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        if step in p['checkpoints']:
            metrics = holdout_metrics(net, hold_pack)
            record = dict(step=step, loss=float(loss.detach()), **metrics,
                          elapsed_seconds=time.perf_counter()-started)
            history.append(record)
            candidate = WholeDeploymentPolicy(net, mean, scale, g)
            candidate.save(out/('checkpoint_'+str(step)+'.pt'), training_seed=p['training_seed'], step=step)
            key = (metrics['mean_reward_regret'],metrics['mse'])
            if best is None or key < best[0]:
                best = key, step
            atomic_json(out/'training_history.json', dict(history=history, selected_step=best[1]))
            print('trained', record, flush=True)
    return WholeDeploymentPolicy.load(out/('checkpoint_'+str(best[1])+'.pt')), best[1]


def evaluate(policy, cfg, episode_seeds, references):
    env = QueuedSFCEnv(cfg, HotspotDynamics(speed_m_s=0))
    rows, decisions, infer_seconds = [], 0, 0.
    started = time.perf_counter()
    try:
        for seed in episode_seeds:
            obs,_ = env.reset(seed=seed)
            policy.reset()
            row = dict(seed=seed, full_horizon_available=len(references[seed]), completed=0,
                       timeout=0,dropped=0,crash_failed=0,reward=0.,energy=0.,latency_sum=0.,steps=0)
            done = False
            while not done:
                tick = time.perf_counter()
                action,_ = policy.predict(obs)
                infer_seconds += time.perf_counter()-tick
                decisions += 1
                obs,reward,terminated,truncated,info = env.step(action)
                done = terminated or truncated
                for key,field in [('completed','completed_count'),('timeout','timeout_count'),
                                  ('dropped','dropped_count'),('crash_failed','crash_failed_count')]:
                    row[key] += int(info.get(field,0))
                row['reward'] += float(reward)
                row['energy'] += float(info.get('total_energy_J',0.))
                row['latency_sum'] += int(info.get('completed_count',0))*float(info.get('avg_latency',0.))
                row['steps'] += 1
            actual = env.episode_arrivals
            if actual != references[seed][:len(actual)]:
                raise AssertionError('Policy-dependent arrival stream')
            if sum(row[k] for k in ['completed','timeout','dropped','crash_failed']) != len(actual):
                raise AssertionError('Task conservation failed')
            row['crashed'] = bool(any(u.is_crashed for u in env.uavs))
            row['arrivals_sha256'] = ledger_hash(actual)
            rows.append(row)
    finally:
        env.close()
    sums = {k:sum(r[k] for r in rows) for k in ['completed','timeout','dropped','crash_failed',
        'full_horizon_available','reward','energy','latency_sum','steps']}
    return dict(name='learned_whole_deployment_track6', learned=True,learned_mobility=False,
        online_simulator_diagnostic=False,inference_uses_simulator=False,
        success_rate_pct=100*sums['completed']/max(1,sums['full_horizon_available']),
        mean_episode_reward=sums['reward']/len(rows),
        crash_episode_rate_pct=100*sum(r['crashed'] for r in rows)/len(rows),
        mean_episode_steps=sums['steps']/len(rows),energy_j_per_executed_step=sums['energy']/max(1,sums['steps']),
        mean_completed_latency_s=sums['latency_sum']/max(1,sums['completed']),
        inference_ms_per_decision=1000*infer_seconds/max(1,decisions),
        elapsed_seconds=time.perf_counter()-started,totals=sums,episodes=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',default='conf/scenarios/queued_whole_training_v1.json')
    ap.add_argument('--output',required=True)
    ap.add_argument('--smoke',action='store_true')
    args = ap.parse_args()
    p = json.loads((ROOT/args.protocol).read_text(encoding='utf8'))
    if p['status'] != 'approved_for_local_test':
        ap.error('Protocol not open for a new run')
    _,cfg = load_protocol(p['scenario_protocol'])
    cfg.update(p['env_overrides'])
    if any(cfg.get(k,0.) != 0. for k in ['PLACEMENT_AFFINITY_BIAS','PLACEMENT_LOAD_BIAS','PLACEMENT_DISTANCE_BIAS']):
        raise ValueError('Public capacity decoder requires zero placement biases')
    if args.smoke:
        p.update(teacher_seeds=[759000,759000],holdout_seeds=[759001,759001],
                 validation_seeds=[759002,759002],confirmation_seeds=[759003,759003],
                 training_steps=3,checkpoints=[3],validation_margins=[0.],baselines=['track6_r0'])
        cfg['MAX_STEPS'] = 3
    for field in ['teacher_seeds','holdout_seeds','validation_seeds','confirmation_seeds']:
        seeds(p[field])
    torch.set_num_threads(2)
    torch.manual_seed(p['training_seed'])
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'protocol.json',p)
    atomic_json(out/'environment.json',cfg)
    files = ['algos/queued_whole_deployment.py','scripts/train_queued_whole.py',
             'algos/hotspot_controllers.py','algos/placement_candidates.py','core/queued_sfc_env.py',
             'core/mobile_hotspot_env.py','core/sfc_env.py','core/execution.py',
             p['scenario_protocol'],args.protocol]
    manifest = {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    status = dict(status='collecting_training',run_id=out.name,pid=os.getpid(),smoke=args.smoke,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256=manifest,started=datetime.now(timezone.utc).isoformat())
    atomic_json(out/'source_manifest.json',status.copy())
    started = time.perf_counter()
    def save_status(**kwargs):
        status.update(kwargs,elapsed_seconds=time.perf_counter()-started)
        atomic_json(out/'status.json',status)
    save_status()
    try:
        data = collect(cfg,p,out,'training',seeds(p['teacher_seeds']))
        save_status(status='collecting_holdout',training_cost=data[3])
        hold = collect(cfg,p,out,'holdout',seeds(p['holdout_seeds']))
        save_status(status='training',holdout_cost=hold[3])
        model,selected_step = train(data,hold,geometry_from_config(cfg),p,out)
        save_status(status='validating',selected_step=selected_step)
        vs = seeds(p['validation_seeds'])
        refs = {s:arrival_reference(cfg,s) for s in vs}
        trials = []
        for margin in p['validation_margins']:
            model.margin = margin
            metrics = evaluate(model,cfg,vs,refs)
            trials.append(dict(margin=margin,metrics=metrics))
            atomic_json(out/'validation.json',dict(seeds=vs,trials=trials))
            print('validation',margin,metrics['success_rate_pct'],metrics['mean_episode_reward'],flush=True)
        chosen = max(trials,key=lambda t:(t['metrics']['crash_episode_rate_pct']<=5.,
                                        t['metrics']['success_rate_pct'],t['metrics']['mean_episode_reward']))
        model.margin = chosen['margin']
        model.save(out/'selected_model.pt',training_seed=p['training_seed'],selected_step=selected_step,
                   run_id=out.name,source_commit=status['source_commit'],inference_uses_simulator=False)
        model = WholeDeploymentPolicy.load(out/'selected_model.pt')
        selection = dict(selected_step=selected_step,selected_margin=model.margin,
            model_sha256=hashlib.sha256((out/'selected_model.pt').read_bytes()).hexdigest(),
            frozen_before_confirmation=True,timestamp=datetime.now(timezone.utc).isoformat())
        atomic_json(out/'selection.json',selection)
        save_status(status='confirming',selection=selection)
        cs = seeds(p['confirmation_seeds'])
        refs = {s:arrival_reference(cfg,s) for s in cs}
        policies = [evaluate(model,cfg,cs,refs)]
        result = dict(seeds=cs,policies=policies,selection=selection,smoke=args.smoke)
        atomic_json(out/'confirmation.json',result)
        for name in p['baselines']:
            policies.append(run_policy(cfg,0.,name,cs,refs))
            atomic_json(out/'confirmation.json',result)
            print('confirmation',name,policies[-1]['success_rate_pct'],flush=True)
        strongest = max(policies[1:],key=lambda m:m['success_rate_pct'])
        learned = policies[0]
        checks = dict(confirmation_size=len(cs)>=50,
            completion=learned['success_rate_pct']-strongest['success_rate_pct']>=.5,
            crash=learned['crash_episode_rate_pct']<=5.,
            reward=learned['mean_episode_reward']>=strongest['mean_episode_reward'])
        result.update(strongest_rule=strongest['name'],checks=checks,
                      comparison=comparison(learned,strongest),passes_this_cohort=all(checks.values()),
                      final_fresh_seeds_and_scratch_43_44_still_required=True)
        atomic_json(out/'confirmation.json',result)
        save_status(status='complete',passes_this_cohort=result['passes_this_cohort'],
                    finished=datetime.now(timezone.utc).isoformat())
        print('complete',json.dumps(dict(checks=checks,comparison=result['comparison'])),flush=True)
    except BaseException as e:
        save_status(status='failed',error=type(e).__name__+': '+str(e))
        raise


if __name__ == '__main__':
    main()
