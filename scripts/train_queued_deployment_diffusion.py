"""Local CPU pilot: distill a joint deployment diffusion actor, then test rules."""
import argparse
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
from threadpoolctl import threadpool_limits
from algos.diffusion_policy_actor import _EpsilonNet
from algos.queued_deployment_diffusion import DeploymentDiffusionPolicy, state_condition, assignment_bits
from algos.queued_whole_tree import WholeTreePolicy, physical_features
from algos.queued_whole_deployment import whole_proposals, whole_features
from algos.hotspot_controllers import HotspotFollower, predicted_observation
from algos.hotspot_shared_motion import geometry_from_config
from core.queued_sfc_env import QueuedSFCEnv
from scripts.experiment_monitor import atomic_json
from scripts.screen_queued_scenario import load_protocol, arrival_reference, run_policy, comparison
from scripts.train_queued_whole import evaluate, seeds


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def teacher_indices(teacher, x, offsets, g):
    values = teacher.estimator.predict(physical_features(x, g))
    chosen = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        i = a+int(np.argmax(values[a:b]))
        if values[i]-values[a] < teacher.margin:
            i = a
        chosen.append(i)
    return np.asarray(chosen)


def load_labeled(paths, teacher, g, refine=False):
    inputs, targets, masks, batches, provenance = [], [], [], [], []
    corrected = 0
    for name in paths:
        path = ROOT/name
        with np.load(path) as data:
            x, y, offsets = data['x'], data['y'], data['offsets']
        selected = teacher_indices(teacher, x, offsets, g)
        original = selected.copy()
        if refine:
            for j, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
                best = a+int(np.argmax(y[a:b]))
                if y[best]-y[selected[j]] > .2:
                    selected[j] = best
            corrected += int(np.sum(selected != original))
        bits, valid = assignment_bits(x[selected])
        inputs.append(state_condition(x[offsets[:-1]], g))
        targets.append(bits); masks.append(valid)
        batches.append((x, y, offsets, original))
        provenance.append(dict(path=name, sha256=sha(path), states=len(selected), candidate_rows=len(x)))
    return np.concatenate(inputs), np.concatenate(targets), np.concatenate(masks), batches, provenance, corrected


def collect_demonstrations(cfg, g, teacher, episode_seeds, out):
    env = QueuedSFCEnv(cfg)
    inputs, targets, masks, records = [], [], [], []
    started = time.perf_counter()
    try:
        for seed in episode_seeds:
            obs, _ = env.reset(seed=seed)
            teacher.reset()
            follower = HotspotFollower(g, speed_limit=6.)
            reward_sum = 0.; done = False; count = 0
            while not done:
                action, _ = teacher.predict(obs)
                motion = follower(obs)
                if not np.array_equal(action[:4], motion):
                    raise AssertionError('Teacher and student flight differ')
                po = predicted_observation(obs, motion, g)
                proposals = whole_proposals(po, g, motion)
                full = whole_features(po, proposals, g)
                selected = np.flatnonzero(np.all(proposals == action, axis=1))
                if len(selected) != 1:
                    raise AssertionError('Teacher action absent from legal proposals')
                target, mask = assignment_bits(full[selected])
                inputs.append(state_condition(full[:1], g)[0])
                targets.append(target[0]); masks.append(mask[0])
                obs, reward, terminated, truncated, _ = env.step(action)
                reward_sum += float(reward); count += 1; done = terminated or truncated
            records.append(dict(seed=seed, steps=count, reward=reward_sum))
            if len(records) % 8 == 0:
                print('teacher episodes', len(records), 'states', len(inputs), flush=True)
    finally:
        env.close()
    arrays = dict(conditions=np.asarray(inputs), targets=np.asarray(targets), masks=np.asarray(masks))
    np.savez_compressed(out/'teacher_demonstrations.npz', **arrays)
    atomic_json(out/'teacher_cost.json', dict(episodes=records, states=len(inputs),
        actual_rollout_env_steps=len(inputs), counterfactual_env_steps=0,
        elapsed_seconds=time.perf_counter()-started, training_only=True))
    return arrays


def audit(policy, batches, g):
    costs, baseline, teacher_costs, agreements = [], [], [], []
    for x, y, offsets, selected in batches:
        generated = policy.generate(state_condition(x[offsets[:-1]], g))
        for j, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
            bits, valid = assignment_bits(x[a:b])
            i = a+int(np.argmin((((bits-generated[j])*valid)**2).sum(-1)))
            costs.append(float(y[a:b].max()-y[i]))
            baseline.append(float(y[a:b].max()-y[a]))
            teacher_costs.append(float(y[a:b].max()-y[selected[j]]))
            agreements.append(int(i == selected[j]))
    return dict(original_reward_regret=float(np.mean(costs)), r0_regret=float(np.mean(baseline)),
                teacher_regret=float(np.mean(teacher_costs)), exact_teacher_agreement=float(np.mean(agreements)))


def evaluate_cohort(policy, teacher, cfg, bounds, baselines, out, phase):
    cohort_seeds = seeds(bounds)
    refs = {s: arrival_reference(cfg, s) for s in cohort_seeds}
    student = evaluate(policy, cfg, cohort_seeds, refs)
    student['name'] = 'whole_deployment_diffusion_fixed_track6'
    policies = [student]
    result = dict(seeds=cohort_seeds, phase=phase, policies=policies)
    atomic_json(out/(phase+'.json'), result)
    # Teacher is evaluated as a separately named diagnostic, never called by
    # the student and excluded from the registered-rule success comparator.
    diagnostic = evaluate(teacher, cfg, cohort_seeds, refs)
    diagnostic['name'] = 'frozen_tree_teacher_diagnostic'
    result['teacher_diagnostic'] = diagnostic
    for name in baselines:
        policies.append(run_policy(cfg, 0., name, cohort_seeds, refs))
        atomic_json(out/(phase+'.json'), result)
        print(phase, name, round(policies[-1]['success_rate_pct'], 4), flush=True)
    strongest = max(policies[1:], key=lambda m: (m['success_rate_pct'], m['mean_episode_reward']))
    result['strongest_rule'] = strongest['name']
    result['comparison'] = comparison(student, strongest)
    result['passes_this_cohort'] = bool(student['success_rate_pct'] >= strongest['success_rate_pct']+.5
        and student['crash_episode_rate_pct'] <= 5.
        and student['mean_episode_reward'] >= strongest['mean_episode_reward'])
    atomic_json(out/(phase+'.json'), result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol', default='conf/scenarios/queued_deployment_diffusion_v1.json')
    ap.add_argument('--output', required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    p = json.loads((ROOT/args.protocol).read_text(encoding='utf8'))
    if p['status'] != 'approved_for_local_test':
        ap.error('Closed experiment protocol')
    if sha(ROOT/p['teacher_model']) != p['teacher_sha256']:
        raise ValueError('Teacher checkpoint hash mismatch')
    _, cfg = load_protocol(p['scenario_protocol']); cfg.update(p['env_overrides'])
    if any(cfg.get(k, 0.) != 0. for k in ['PLACEMENT_AFFINITY_BIAS', 'PLACEMENT_LOAD_BIAS', 'PLACEMENT_DISTANCE_BIAS']):
        raise ValueError('Capacity decoder requires zero placement biases')
    if args.smoke:
        p.update(teacher_rollout_seeds=[779700, 779700], checkpoints=[2],
                 validation_seeds=p['smoke_seeds'], baselines=['track6_r0'])
    g = geometry_from_config(cfg)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    atomic_json(out/'protocol.json', p); atomic_json(out/'environment.json', cfg)
    files = ['algos/queued_deployment_diffusion.py', 'scripts/train_queued_deployment_diffusion.py',
             'algos/diffusion_policy_actor.py', 'algos/queued_whole_tree.py', 'algos/queued_whole_deployment.py',
             'algos/hotspot_controllers.py', 'algos/placement_candidates.py', 'core/queued_sfc_env.py',
             'core/sfc_env.py', 'core/execution.py', 'scripts/train_queued_whole.py',
             'scripts/screen_queued_scenario.py', p['scenario_protocol'], args.protocol]
    source = out/'scientific_sources'; source.mkdir()
    for name in files:
        target = source/name; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    status = dict(status='preparing_data', smoke=args.smoke, pid=os.getpid(), run_id=out.name,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source_sha256={f: sha(ROOT/f) for f in files},
        started=datetime.now(timezone.utc).isoformat(), inference_uses_teacher=False,
        inference_uses_simulator=False, learned_flight=False, sac_training=False)
    atomic_json(out/'source_manifest.json', status.copy())
    started = time.perf_counter()
    def update(**kwargs):
        status.update(kwargs, elapsed_seconds=time.perf_counter()-started)
        atomic_json(out/'status.json', status)
    update()
    try:
        torch.set_num_threads(2); torch.manual_seed(p['training_seed'])
        rng = np.random.default_rng(p['training_seed'])
        teacher = WholeTreePolicy.load(ROOT/p['teacher_model'])
        train_x, train_y, train_m, _, provenance, corrected = load_labeled(p['training_data'], teacher, g, refine=True)
        _, _, _, holdout, hp, _ = load_labeled(p['holdout_data'], teacher, g)
        demo = collect_demonstrations(cfg, g, teacher, seeds(p['teacher_rollout_seeds']), out)
        train_x = np.concatenate([train_x, demo['conditions']])
        train_y = np.concatenate([train_y, demo['targets']])
        train_m = np.concatenate([train_m, demo['masks']])
        np.savez_compressed(out/'student_training_data.npz', conditions=train_x, targets=train_y, masks=train_m)
        atomic_json(out/'data_provenance.json', dict(training=provenance, holdout=hp,
            teacher_model=p['teacher_model'], teacher_sha256=p['teacher_sha256'],
            corrected_training_targets=corrected, states=len(train_x), fresh_counterfactual_steps=0,
            reused_training_labels=True, reused_student_weights=False,
            teacher_demonstrations_sha256=sha(out/'teacher_demonstrations.npz'),
            merged_data_sha256=sha(out/'student_training_data.npz')))
        mean = train_x.mean(0); scale = np.maximum(train_x.std(0), .01)
        x = torch.tensor(np.clip((train_x-mean)/scale, -10., 10.), dtype=torch.float32)
        target = torch.tensor(train_y); mask = torch.tensor(train_m)
        net = _EpsilonNet(x.shape[1], 8, hidden_dim=p['hidden'])
        policy = DeploymentDiffusionPolicy(net, mean, scale, g, p['diffusion_steps'], p['hidden'])
        optimizer = torch.optim.Adam(net.parameters(), lr=p['learning_rate'])
        abar = policy.schedule['alphas_cumprod']
        history = []; best = None; previous = 0
        update(status='training', states=len(x))
        for checkpoint in p['checkpoints']:
            net.train(); losses = []
            for step in range(previous, checkpoint):
                ids = rng.integers(0, len(x), size=p['batch_size'])
                clean = target[ids]; valid = mask[ids]
                ts = torch.randint(p['diffusion_steps'], (len(ids),))
                noise = torch.randn_like(clean)
                noisy = abar[ts, None].sqrt()*clean+(1-abar[ts, None]).sqrt()*noise
                predicted = net(x[ids], noisy, ts)
                denom = valid.sum().clamp_min(1.)
                loss = (((predicted-clean)**2)*valid).sum()/denom
                loss += .1*(F.binary_cross_entropy_with_logits(2*predicted, (clean+1)/2, reduction='none')*valid).sum()/denom
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step(); losses.append(float(loss.detach()))
            net.eval()
            measured = audit(policy, holdout, g)
            path = out/f'checkpoint_{checkpoint}.pt'
            policy.save(path, training_seed=p['training_seed'], updates=checkpoint,
                        teacher_sha256=p['teacher_sha256'])
            record = dict(updates=checkpoint, loss=float(np.mean(losses)), holdout=measured,
                          checkpoint=path.name, sha256=sha(path), elapsed_seconds=time.perf_counter()-started)
            history.append(record)
            if best is None or measured['original_reward_regret'] < best['holdout']['original_reward_regret']:
                best = record.copy()
            atomic_json(out/'training_history.json', dict(history=history, selected=best))
            update(status='training', last_checkpoint=record)
            print('checkpoint', checkpoint, 'holdout', measured, flush=True)
            previous = checkpoint
        selected = out/'selected_model.pt'; selected.write_bytes((out/best['checkpoint']).read_bytes())
        selection = dict(**best, selected_model_sha256=sha(selected), frozen_before_validation=True)
        atomic_json(out/'selection.json', selection)
        policy = DeploymentDiffusionPolicy.load(selected)
        update(status='validation', selection=selection)
        validation = evaluate_cohort(policy, teacher, cfg, p['validation_seeds'], p['baselines'], out, 'validation')
        confirmation = None
        if validation['passes_this_cohort'] and not args.smoke:
            update(status='confirmation')
            confirmation = evaluate_cohort(policy, teacher, cfg, p['confirmation_seeds'], p['baselines'], out, 'confirmation')
        update(status='complete', validation_gate_passed=validation['passes_this_cohort'],
               confirmation_run=confirmation is not None,
               passes_confirmation=bool(confirmation and confirmation['passes_this_cohort']),
               pilot_only=True, final_test_and_independent_replicas_not_performed=True,
               finished=datetime.now(timezone.utc).isoformat())
        print('COMPLETE', json.dumps(status), flush=True)
    except BaseException as error:
        update(status='failed', error=repr(error)); raise


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
