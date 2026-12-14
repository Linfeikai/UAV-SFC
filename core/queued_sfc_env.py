"""Small admission queues; original flight and slot-bounded execution are retained.
Only UNADMITTED tasks persist: this is not cross-slot CPU checkpointing.
"""
import copy
from collections import deque
import hashlib
import json
import gymnasium as gym
import numpy as np
from core.mobile_hotspot_env import MobileHotspotSFCEnv, HotspotDynamics
from core.uenode import UENode
from core.sfc import SFC, VNF
from core.sfc_config import SFC_STRUCTURES, VNF_TEMPLATES


def task_record(task):
    return dict(id=task.sfc_id, ue=task.ue_id, arrival=task.arrival_time,
                deadline=task.deadline,
                vnfs=[[v.vnf_type, v.data_in, v.data_out, v.required_cycles]
                      for v in task.vnf_chain])


def ledger_hash(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


class ProfileUENode(UENode):
    def reset(self, **kwargs):
        self.sequence = 0
        self.last_arrivals = []
        return super().reset(**kwargs)

    def generate_task(self, current_time):
        self.last_arrivals = []
        count = int(self.rng.poisson(self.arrival_prob))
        for _ in range(count):
            bits = int(self.rng.integers(self.task_profile['data_bits_min'],
                                       self.task_profile['data_bits_max'] + 1))
            structure = getattr(self, 'structures', SFC_STRUCTURES)[self.nodetype]
            # TOTAL chain work before hardware slowdown, not per-stage cycles/bit.
            stage_cycles = bits * self.task_profile['cycles_per_initial_bit'] / len(structure)
            data = bits
            vnfs = []
            for index, name in enumerate(structure):
                out = int(data * VNF_TEMPLATES[name]['scaling_factor'])
                vnfs.append(VNF(index, name, data, out, stage_cycles))
                data = out
            task = SFC(f'UE{self.node_id}_J{self.sequence}', self.node_id,
                       float(current_time), float(current_time + self.task_profile['deadline_s']), vnfs)
            self.sequence += 1
            self.task_buffer.append(task)
            self.last_arrivals.append(task_record(task))
        return count


class QueuedSFCEnv(MobileHotspotSFCEnv):
    SCENARIO_VERSION = 'small_queued_sfc_v1'

    def __init__(self, config, dynamics=None):
        self._waiting = None
        self.episode_arrivals = []
        self.last_arrivals = []
        self.queue_expired = self.queue_overflow = 0
        self._queue_ready = False
        cfg = copy.deepcopy(config)
        self.profile = cfg['TASK_PROFILE']
        self.queue_capacity = int(cfg['QUEUE_CAPACITY_PER_UE'])
        self.persist_waiting = bool(cfg['PERSIST_WAITING'])
        if self.queue_capacity < 1 or self.profile['deadline_s'] <= 0:
            raise ValueError('Queue capacity/deadline must be positive')
        super().__init__(config=cfg, dynamics=dynamics or HotspotDynamics(speed_m_s=0))
        self._max_data = float(self.profile['data_bits_max'])
        self._max_total_cycles = self._max_data * self.profile['cycles_per_initial_bit']
        self._max_cycles_per_vnf = self._max_total_cycles / min(len(s) for s in SFC_STRUCTURES.values())
        self.observation_space = gym.spaces.Dict(dict(self.observation_space.spaces,
            queue_context=gym.spaces.Box(0., 1., (self.ue_num * 3,), dtype=np.float32)))
        self._queue_ready = True

    def _create_entities(self):
        super()._create_entities()
        self.ues = [ProfileUENode(node_id=u.node_id, nodetype=u.nodetype,
                    arrival_prob=u.arrival_prob, deadline_factor=u.deadline_factor)
                    for u in self.ues]
        for ue in self.ues:
            ue.task_profile = self.profile

    def _collect_arrivals(self):
        self.last_arrivals = [row for ue in self.ues for row in ue.last_arrivals]
        self.episode_arrivals.extend(self.last_arrivals)
        self.queue_overflow = 0
        for ue in self.ues:
            while len(ue.task_buffer) > self.queue_capacity:
                ue.task_buffer.pop().status = -3
                self.queue_overflow += 1

    def _refresh_candidates(self):
        rows = [(i, u.task_buffer[0]) for i, u in enumerate(self.ues) if u.task_buffer]
        rows.sort(key=lambda row: row[1].deadline)
        self.current_cand_tasks = rows[:self.M]

    def reset(self, **kwargs):
        self._waiting = None
        self.episode_arrivals = []
        self.last_arrivals = []
        self.queue_expired = self.queue_overflow = 0
        _, info = super().reset(**kwargs)
        self._collect_arrivals()
        self._refresh_candidates()
        self._initial_overflow = self.queue_overflow
        return self._get_obs(), info

    def _update_state(self):
        self.queue_expired = 0
        if self._waiting is not None:
            for ue, waiting in zip(self.ues, self._waiting):
                ue.task_buffer.extend(waiting)
            self._waiting = None
        for ue in self.ues:
            kept = deque()
            for task in ue.task_buffer:
                if task.deadline <= self.current_time:
                    task.status = -1
                    self.queue_expired += 1
                else:
                    kept.append(task)
            ue.task_buffer = kept
        # Count exactly arrival batches 0..MAX_STEPS-1, never an unused final batch.
        if self.current_step >= self.config['MAX_STEPS']:
            self.last_arrivals = []
            self.queue_overflow = 0
            self.current_step_gen = 0
            if self._hotspot_ready:
                self._position_users(self.current_time)
        else:
            super()._update_state()
            self._collect_arrivals()

    def _get_obs(self):
        obs = super()._get_obs()
        if self._queue_ready:
            context = []
            for ue in self.ues:
                tasks = list(ue.task_buffer)
                context.extend([len(tasks) / self.queue_capacity,
                    min(1., (self.current_time - tasks[0].arrival_time) / self.profile['deadline_s']) if tasks else 0.,
                    min(1., sum(t.total_cycles for t in tasks) /
                        (self.queue_capacity * self._max_total_cycles))])
            obs['queue_context'] = np.asarray(context, dtype=np.float32)
        return obs

    def step(self, action):
        all_on_table = sum(len(u.task_buffer) for u in self.ues)
        initial_overflow = getattr(self, '_initial_overflow', 0)
        self._initial_overflow = 0
        if self.persist_waiting:
            chosen = {id(task) for _, task in self.current_cand_tasks[:self.K]}
            self._waiting = []
            for ue in self.ues:
                selected, waiting = deque(), deque()
                for task in ue.task_buffer:
                    (selected if id(task) in chosen else waiting).append(task)
                ue.task_buffer = selected
                self._waiting.append(waiting)
        obs, reward, terminated, truncated, info = super().step(action)
        info = dict(info)
        if terminated:
            # Both parent crash paths skip _update_state: settle stashed tasks once.
            stashed = sum(len(q) for q in self._waiting) if self._waiting is not None else 0
            self._waiting = None
            info['crash_failed_count'] = int(info.get('crash_failed_count', 0)) + stashed
            info['failed_count'] = int(info.get('failed_count', 0)) + stashed
            info['dropped_count'] = int(info.get('dropped_count', 0)) + initial_overflow
            info['failed_count'] += initial_overflow
            info['count/crash_fail'] = info['crash_failed_count']
            info['count/dropped'] = info['dropped_count']
            info['total_available'] = all_on_table
            info.update(queue_expired_count=0, queue_overflow_count=initial_overflow,
                        cutoff_pending_count=0, queue_waiting_count=0)
            return obs, reward, terminated, truncated, info
        overflow = self.queue_overflow + initial_overflow
        expired = self.queue_expired
        pending = sum(len(u.task_buffer) for u in self.ues)
        cutoff = pending if truncated else 0
        adjustment = expired * self.config['RWD_TIMEOUT'] + (overflow + cutoff) * self.config['RWD_DROP']
        reward += adjustment
        info['timeout_count'] = int(info.get('timeout_count', 0)) + expired
        info['dropped_count'] = int(info.get('dropped_count', 0)) + overflow + cutoff
        info['failed_count'] = int(info.get('failed_count', 0)) + expired + overflow + cutoff
        info['total_available'] = all_on_table
        info.update(queue_expired_count=expired, queue_overflow_count=overflow,
                    queue_waiting_count=pending - cutoff, cutoff_pending_count=cutoff,
                    r_queue_adjustment=float(adjustment))
        info['count/timeout'] = info['timeout_count']
        info['count/dropped'] = info['dropped_count']
        self._refresh_candidates()
        return self._get_obs(), float(reward), terminated, truncated, info
