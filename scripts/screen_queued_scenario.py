"""Matched-arrival small-queue screening; no trained-policy claims."""
import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from core.env_config import Nodetype
from core.mobile_hotspot_env import HotspotDynamics
from core.queued_sfc_env import QueuedSFCEnv, ledger_hash
from algos.hotspot_shared_motion import geometry_from_config
from algos.hotspot_controllers import HotspotFollower, controlled_placement_candidates
from test.evalu import smart_heuristic_policy
from test.cpu_model_eval import observation_heuristic_policy
from scripts.screen_hotspot_scenario import comparison


def load_protocol(path='conf/scenarios/small_queued_sfc_v1.json'):
    protocol = json.loads(Path(path).read_text(encoding='utf-8'))
    cfg = protocol['env_config']
    for key in ['NODE_TYPE_DISTRIBUTION', 'DATA_SIZE_RANGES']:
        cfg[key] = {Nodetype[k]: v for k, v in cfg[key].items()}
    return protocol, cfg


def arrival_reference(cfg, seed):
    env = QueuedSFCEnv(cfg, HotspotDynamics(speed_m_s=0))
    try:
        env.reset(seed=seed)
        for step in range(1, cfg['MAX_STEPS']):
            env.current_step = step
            env.current_time = step * env.time_slot
            # No policy steps: generator consumes only its private per-UE RNG.
            for ue in env.ues:
                ue.task_buffer.clear()
            env._update_state()
        return copy.deepcopy(env.episode_arrivals)
    finally:
        env.close()


def policy_action(env, obs, name, follower):
    g = geometry_from_config(env.config)
    if name == 'full_state':
        return smart_heuristic_policy(env), 0
    if name == 'observation_only':
        return observation_heuristic_policy(obs, n_uavs=g.n_uavs, m_candidates=g.m_candidates,
            decision_tasks=g.decision_tasks, max_vnf_len=g.max_vnf_len, grid_res=g.grid_res), 0
    selector = name.startswith(('selector_', 'exhaustive_'))
    if name in ['exhaustive_full_state', 'exhaustive_track6']:
        base = (smart_heuristic_policy(env) if name == 'exhaustive_full_state' else
                controlled_placement_candidates(obs, g, follower)[0])
        valid = np.asarray(obs['placement_context']).reshape(g.decision_tasks, g.max_vnf_len, g.n_uavs+1)[:, :, -1] > .5
        if valid.sum() > 8 or g.n_uavs != 2:
            raise ValueError('Exhaustive diagnostic limited to 2 UAVs and 8 VNFs')
        proposals = [base]
        for mapping in itertools.product(range(g.n_uavs), repeat=int(valid.sum())):
            logits = np.full((g.decision_tasks, g.max_vnf_len, g.n_uavs), -.8, dtype=np.float32)
            for (k,l), u in zip(np.argwhere(valid), mapping):
                logits[k,l,u] = .8
            proposals.append(np.concatenate([base[:2*g.n_uavs],logits.ravel()]))
        proposals = np.asarray(proposals, dtype=np.float32)
    elif name == 'selector_full_state':
        base = smart_heuristic_policy(env)
        proposals = controlled_placement_candidates(obs, g, lambda _: base[:2*g.n_uavs])
        proposals = np.vstack([proposals, base])
    else:
        proposals = controlled_placement_candidates(obs, g, follower)
    if not selector:
        return proposals[int(name.rsplit('r', 1)[1])], 0
    scores = []
    for action in proposals:
        # These objects are immutable during step; arrival history is audit-only.
        memo = {id(env.config): env.config, id(env.observation_space): env.observation_space,
                id(env.action_space): env.action_space, id(env.episode_arrivals): []}
        branch = copy.deepcopy(env, memo)
        try:
            _, reward, _, _, info = branch.step(action)
            scores.append((reward, int(info.get('completed_count', 0)), -info.get('total_energy_J', 0.)))
        finally:
            branch.close()
    index = max(range(len(scores)), key=lambda i: scores[i])
    return proposals[index], len(proposals)


def run_policy(cfg, speed, name, seeds, references):
    env = QueuedSFCEnv(cfg, HotspotDynamics(speed_m_s=speed))
    started = time.perf_counter()
    rows, branches = [], 0
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            g = geometry_from_config(cfg)
            follower = HotspotFollower(g, speed_limit=6.) if 'track6' in name else None
            row = dict(seed=seed, full_horizon_available=len(references[seed]),
                completed=0, timeout=0, dropped=0, crash_failed=0,
                expired_waiting=0, overflow=0, cutoff=0, reward=0., energy=0.,
                latency_sum=0., steps=0, queue_sum=0, demand_cycles=0., capacity_cycles=0.,
                selected_tasks=0, selected_best_case_cpu_s=0., selected_uplink_s=0.)
            done = False
            while not done:
                # Head/backlog contents are policy-dependent; compare arrivals only.
                for _, task in env.current_cand_tasks[:cfg['K']]:
                    row['selected_tasks'] += 1
                    row['selected_best_case_cpu_s'] += sum(
                        min(v.required_cycles / (u.cpu_freq * env._vnf_affinity(i, v))
                            for i, u in enumerate(env.uavs)) for v in task.vnf_chain)
                    row['selected_uplink_s'] += min(task.total_data_in / env._calculate_rate(
                        env.ues[task.ue_id].loc, u.loc, cfg['P_UPLINK'], 'UAV_UE') for u in env.uavs)
                action, cost = policy_action(env, obs, name, follower)
                branches += cost
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                row['completed'] += int(info.get('completed_count', 0))
                row['timeout'] += int(info.get('timeout_count', 0))
                row['dropped'] += int(info.get('dropped_count', 0))
                row['crash_failed'] += int(info.get('crash_failed_count', 0))
                row['expired_waiting'] += int(info.get('queue_expired_count', 0))
                row['overflow'] += int(info.get('queue_overflow_count', 0))
                row['cutoff'] += int(info.get('cutoff_pending_count', 0))
                row['queue_sum'] += int(info.get('queue_waiting_count', 0))
                row['reward'] += float(reward)
                row['energy'] += float(info.get('total_energy_J', 0))
                row['latency_sum'] += int(info.get('completed_count', 0)) * float(info.get('avg_latency', 0))
                row['capacity_cycles'] += cfg['NUM_UAVS'] * cfg['UAV_CPU_FREQ'] * (cfg['TIME_SLOT_DURATION'] - cfg['DT_FLY'])
                row['steps'] += 1
            actual = env.episode_arrivals
            if actual != references[seed][:len(actual)]:
                raise AssertionError('New-arrival stream changed with policy')
            row['arrivals_sha256'] = ledger_hash(actual)
            row['full_horizon_arrivals_sha256'] = ledger_hash(references[seed])
            row['demand_cycles'] = sum(sum(v[3] for v in t['vnfs']) for t in references[seed])
            row['generated_before_stop'] = len(actual)
            row['crashed'] = bool(any(u.is_crashed for u in env.uavs))
            if not row['crashed']:
                if row['completed'] + row['timeout'] + row['dropped'] + row['crash_failed'] != len(actual):
                    raise AssertionError(('Task conservation', name, seed, row, len(actual)))
                if actual != references[seed]:
                    raise AssertionError('Missing/trailing arrival batch')
            row['success_rate_pct'] = 100 * row['completed'] / max(1, row['full_horizon_available'])
            rows.append(row)
            if name.startswith('exhaustive_'):
                print('diagnostic episode', name, seed, 'completed', row['completed'],
                      'of', row['full_horizon_available'], flush=True)
    finally:
        env.close()
    sums = {k: sum(r[k] for r in rows) for k in [
        'completed','timeout','dropped','crash_failed','expired_waiting','overflow','cutoff',
        'full_horizon_available','reward','energy','latency_sum','steps','queue_sum',
        'demand_cycles','capacity_cycles','selected_tasks','selected_best_case_cpu_s','selected_uplink_s']}
    return dict(name=name, learned=False, online_simulator_diagnostic=name.startswith(('selector_', 'exhaustive_')),
        success_rate_pct=100*sums['completed']/max(1,sums['full_horizon_available']),
        mean_episode_reward=sums['reward']/len(rows),
        crash_episode_rate_pct=100*sum(r['crashed'] for r in rows)/len(rows),
        mean_episode_steps=sums['steps']/len(rows),
        energy_j_per_executed_step=sums['energy']/max(1,sums['steps']),
        mean_completed_latency_s=sums['latency_sum']/max(1,sums['completed']),
        mean_waiting_queue=sums['queue_sum']/max(1,sums['steps']),
        raw_offered_cycles_capacity_ratio=sums['demand_cycles']/max(1,sums['capacity_cycles']),
        mean_selected_best_case_cpu_s=sums['selected_best_case_cpu_s']/max(1,sums['selected_tasks']),
        mean_selected_best_current_uplink_s=sums['selected_uplink_s']/max(1,sums['selected_tasks']),
        elapsed_seconds=time.perf_counter()-started, counterfactual_env_steps=branches,
        totals=sums, episodes=rows)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol', default='conf/scenarios/small_queued_sfc_v1.json')
    ap.add_argument('--episodes', type=int, default=6)
    ap.add_argument('--seed', type=int, default=737000)
    ap.add_argument('--variants', nargs='+')
    ap.add_argument('--speeds', type=float, nargs='+', default=[0., 1.])
    ap.add_argument('--policies', nargs='+')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    protocol, base = load_protocol(args.protocol)
    seeds = list(range(args.seed, args.seed+args.episodes))
    if any(735000 <= s <= 735099 for s in seeds):
        ap.error('Reserved final seeds cannot be used for scenario screening')
    selected = [v for v in protocol['variants'] if args.variants is None or v['name'] in args.variants]
    results = dict(protocol=protocol, seeds=seeds, phase='scenario_screen_not_confirmation', cases=[])
    started = time.perf_counter()
    for variant in selected:
        cfg = copy.deepcopy(base)
        cfg.update(UAV_CPU_FREQ=variant['cpu_hz'], PERSIST_WAITING=variant['persist'])
        cfg.update(copy.deepcopy(variant.get('overrides', {})))
        refs = {s: arrival_reference(cfg, s) for s in seeds}
        for speed in args.speeds:
            case = dict(variant=variant, speed_m_s=speed, policies=[])
            results['cases'].append(case)
            for name in args.policies or protocol['policies']:
                result = run_policy(cfg, speed, name, seeds, refs)
                case['policies'].append(result)
                print(variant['name'],speed,name,round(result['success_rate_pct'],4),
                      'reward',round(result['mean_episode_reward'],3),
                      'seconds',round(result['elapsed_seconds'],2),flush=True)
                results['elapsed_seconds'] = time.perf_counter()-started
                save(args.output, results)
            baselines = [p for p in case['policies'] if not p['online_simulator_diagnostic']]
            strongest = max(baselines, key=lambda p: p['success_rate_pct'])
            case['strongest_registered_rule'] = strongest['name']
            case['comparisons'] = [dict(policy=p['name'], **comparison(p,strongest)) for p in case['policies']]
            save(args.output, results)
    print('saved', args.output, flush=True)


if __name__ == '__main__':
    main()
