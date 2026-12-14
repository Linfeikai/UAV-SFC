"""V2: immutable routes, resumable radio links and processor sharing."""
from dataclasses import dataclass
import gymnasium as gym
import numpy as np
from core.queued_sfc_env import QueuedSFCEnv, HotspotDynamics
from core.sfc import SFC
from core.node_types import Nodetype
from core.sfc_config import VNF_TEMPLATES

EPS = 1e-9


@dataclass
class Job:
    task: SFC
    route: tuple
    bits: float
    cpu: float = 0.0  # seconds on an otherwise idle CPU

    @property
    def node(self):
        return self.route[self.task.current_vnf_index]


def advance(env, start, end):
    """Resume at the new positions. Parallel independent links as in V1."""
    now = start
    busy = np.zeros(env.N)
    tx = np.zeros(env.N)
    finished, expired = [], []
    rates = {}
    while env.jobs:
        live = []
        for job in env.jobs:
            task = job.task
            if job.bits <= EPS and job.cpu <= EPS:
                task.get_current_vnf().processed = True
                task.current_vnf_index += 1
                if task.is_completed:
                    task.status, task.finished_time = 1, now
                    finished.append(task)
                    continue
                if job.route[task.current_vnf_index-1] != job.node:
                    job.bits = task.get_current_vnf().data_in
                else:
                    job.cpu = env.duration(job.node, task.get_current_vnf())
            if task.deadline <= now + EPS:
                task.status = -1
                expired.append(task)
            else:
                live.append(job)
        env.jobs = live
        if not live or now >= end - EPS:
            break
        dt = min(end, min(j.task.deadline for j in live)) - now
        groups = [[] for _ in range(env.N)]
        links = []
        for job in live:
            if job.bits <= EPS:
                groups[job.node].append(job)
                continue
            i = job.task.current_vnf_index
            src = job.route[i-1] if i else job.task.ue_id
            key = (bool(i), src, job.node)
            if key not in rates:
                origin = env.uavs[src] if i else env.ues[src]
                power = env.config['UAV_P_TX_CROSS' if i else 'P_UPLINK']
                rates[key] = max(1e-9, env._calculate_rate(origin.loc, env.uavs[job.node].loc,
                                                          power, 'UAV_UAV' if i else 'UAV_UE'))
            rate = rates[key]
            links.append((job, src if i else None, rate))
            dt = min(dt, job.bits / rate)
        for group in groups:
            if group:
                dt = min(dt, len(group) * min(j.cpu for j in group))
        if dt <= 0:
            raise RuntimeError('V2 clock stalled')
        for u, group in enumerate(groups):
            if group:
                busy[u] += dt
                for j in group:
                    j.cpu -= dt / len(group)
        for j, src, rate in links:
            if src is not None:
                tx[src] += dt * env.config['UAV_P_TX_CROSS']
            if j.bits / rate <= dt + 1e-12:
                j.bits = 0.
                j.cpu = env.duration(j.node, j.task.get_current_vnf())
            else:
                j.bits -= rate * dt
        now += dt
    return finished, expired, busy, tx


class DynamicSFC(QueuedSFCEnv):
    SCENARIO_VERSION = 'dynamic_sfc_v2'

    def __init__(self, config):
        self.jobs = []
        super().__init__(config, HotspotDynamics(speed_m_s=config['HOTSPOT_SPEED']))
        self.support = [set(row) for row in config['SUPPORT']]
        chains = {Nodetype[k]: v for k, v in config['CHAINS'].items()}
        names = set().union(*chains.values())
        if (len(self.support) != self.N or not names <= set.union(*self.support)
                or not names <= VNF_TEMPLATES.keys() or any(not 1 <= len(v) <= self.L for v in chains.values())
                or any(u.cpu_freq <= 0 for u in self.uavs)):
            raise ValueError('Infeasible V2 configuration')
        for ue in self.ues:
            ue.structures = chains
        self.observation_space = gym.spaces.Dict(dict(self.observation_space.spaces,
            support=gym.spaces.Box(0., 1., (self.K,self.L,self.N), dtype=np.float32),
            backlog_s=gym.spaces.Box(0., np.inf, (self.N,), dtype=np.float32)))

    def reset(self, **kwargs):
        self.jobs = []
        return super().reset(**kwargs)

    def duration(self, node, vnf):
        return vnf.required_cycles / (self.uavs[node].cpu_freq * self._vnf_affinity(node,vnf))

    def mask(self):
        mask = np.zeros((self.K,self.L,self.N),np.float32)
        for k,(_,task) in enumerate(self.current_cand_tasks[:self.K]):
            for i,v in enumerate(task.vnf_chain):
                mask[k,i] = [not self.config['HARD_SUPPORT'] or v.vnf_type in row for row in self.support]
        return mask

    def _get_obs(self):
        obs = super()._get_obs()
        if hasattr(self,'support'):
            work = np.zeros(self.N,np.float32)
            for job in self.jobs:
                i = job.task.current_vnf_index
                work[job.node] += job.cpu if not job.bits else self.duration(job.node,job.task.get_current_vnf())
                for j in range(i+1,len(job.route)):
                    work[job.route[j]] += self.duration(job.route[j],job.task.vnf_chain[j])
            obs.update(support=self.mask(),backlog_s=work)
        return obs

    def step(self, action):
        action = np.asarray(action)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('invalid action')
        cfg = self.config
        end = self.current_time + self.time_slot
        self.current_step += 1
        flight = self._handle_mobility_and_energy(action[:2*self.N].reshape(self.N,2))
        self.current_time += self.dt_fly
        initial = self._initial_overflow if self.current_step == 1 else 0
        mappings = {}
        if flight['is_crashed']:
            failed = len(self.jobs) + sum(len(u.task_buffer) for u in self.ues)
            self.jobs.clear()
            for u in self.ues:
                u.task_buffer.clear()
            self._refresh_candidates()
            return self._get_obs(), cfg['RWD_CRASH'], True, False, dict(completed=0, timeout=0,
                dropped=initial, crash_failed=failed, latency=0., energy=flight['energy_cost'],
                carry=0, waiting=0, busy=0., mappings={})
        self._handle_charging()
        logits = action[2*self.N:].reshape(self.K,self.L,self.N)
        choices = np.where(self.mask(),logits,-np.inf).argmax(-1)
        for k,(ue,task) in enumerate(self.current_cand_tasks[:self.K]):
            taken = self.ues[ue].task_buffer.popleft()
            assert taken is task
            route = tuple(map(int,choices[k,:len(task.vnf_chain)]))
            self.jobs.append(Job(task,route,task.total_data_in))
            mappings[task.sfc_id] = route
        done, late, busy, tx = advance(self,self.current_time,end)
        billing = self._bill_uav_energy(dict(uav_busy_time=busy,uav_tx_energy_bill=tx,
            uav_total_cycles=busy*np.array([u.cpu_freq for u in self.uavs])))
        crashed = billing['uav_crashed']
        self.current_time = end
        cutoff = self.current_step >= cfg['MAX_STEPS']
        if not crashed:
            self._update_state()
        waiting = sum(len(u.task_buffer) for u in self.ues)
        dropped = initial + (0 if crashed else self.queue_overflow)
        timeout = len(late) + (0 if crashed else self.queue_expired)
        failed = 0
        if crashed:
            failed = waiting + len(self.jobs)
        elif cutoff:
            dropped += waiting + len(self.jobs)
        elif not cfg['CARRY']:
            timeout += len(self.jobs)
            self.jobs.clear()
        if crashed or cutoff:
            self.jobs.clear()
            for u in self.ues:
                u.task_buffer.clear()
            waiting = 0
        self._refresh_candidates()
        latency = sum(t.finished_time-t.arrival_time for t in done)
        points = sum(cfg['RWD_SUCCESS']+cfg['RWD_LATENCY_BONUS']*(1-(t.finished_time-t.arrival_time)/
                     (t.deadline-t.arrival_time)) for t in done)
        points += dropped*cfg['RWD_DROP'] + timeout*cfg['RWD_TIMEOUT']
        reward, info = self._calculate_reward(dict(rewards=[points],total_compute_energy=float(
            billing['uav_compute_energy'].sum()),total_tx_energy=float(tx.sum())),flight)
        return self._get_obs(), cfg['RWD_CRASH'] if crashed else reward, crashed, cutoff and not crashed, dict(
            completed=len(done),timeout=timeout,dropped=dropped,crash_failed=failed,latency=latency,
            energy=info['total_energy_J'],carry=len(self.jobs),waiting=waiting,busy=float(busy.sum()),
            mappings=mappings,finished=[t.sfc_id for t in done])
