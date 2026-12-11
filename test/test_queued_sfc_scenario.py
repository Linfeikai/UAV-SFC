"""Scientific invariants: arrivals, backlog, deadline, crash, truncation."""
import copy
import pickle
import unittest
from unittest.mock import patch
import numpy as np
from core.queued_sfc_env import QueuedSFCEnv, task_record, ledger_hash
from core.mobile_hotspot_env import HotspotDynamics
from core.sfc import SFC, VNF
from scripts.screen_queued_scenario import load_protocol, arrival_reference, run_policy, policy_action
from algos.hotspot_shared_motion import geometry_from_config
from algos.placement_candidates import placement_candidates


class QueuedScenarioTests(unittest.TestCase):
    def config(self):
        return copy.deepcopy(load_protocol()[1])

    def env(self, cfg=None):
        env = QueuedSFCEnv(cfg or self.config())
        self.addCleanup(env.close)
        return env

    def action(self, env, obs):
        return placement_candidates(obs, geometry_from_config(env.config))[0]

    def inject(self, env, count=5, deadline=6.):
        for ue in env.ues:
            ue.task_buffer.clear()
        tasks = []
        for index in range(count):
            task = SFC(f'manual{index}', index % env.ue_num, 0., deadline,
                       [VNF(0, 'Firewall', 1000, 1000, 1000)])
            env.ues[index % env.ue_num].task_buffer.append(task)
            tasks.append(task)
        env._refresh_candidates()
        return tasks

    def test_action_dimensions_and_real_task_profile(self):
        env = self.env()
        obs, _ = env.reset(seed=737003)
        self.assertEqual(env.action_space.shape, (20,))
        self.assertEqual(obs['queue_context'].shape, (24,))
        self.assertTrue(env.observation_space.contains(obs))
        for record in env.episode_arrivals:
            bits = record['vnfs'][0][1]
            self.assertTrue(500000 <= bits <= 1000000)
            self.assertAlmostEqual(sum(v[3] for v in record['vnfs']), bits*1000)
            self.assertEqual(record['deadline']-record['arrival'], 6.)

    def test_unadmitted_tasks_wait_instead_of_drop(self):
        cfg = self.config(); cfg['ARRIVAL_PROB'] = 0.
        env = self.env(cfg); env.reset(seed=5)
        tasks = self.inject(env)
        obs, reward, terminated, truncated, info = env.step(self.action(env,env._get_obs()))
        remaining = [t for u in env.ues for t in u.task_buffer]
        self.assertEqual({id(t) for t in remaining}, {id(t) for t in tasks[2:]})
        self.assertEqual(info['unpicked_count'], 0)
        self.assertEqual(info['dropped_count'], 0)
        self.assertEqual(info['queue_waiting_count'], 3)
        self.assertEqual(info['actually_picked'], 2)
        self.assertTrue(env.observation_space.contains(obs))

    def test_waiting_deadline_and_reward_accounted(self):
        cfg = self.config();cfg['ARRIVAL_PROB'] = 0.
        env = self.env(cfg);env.reset(seed=5)
        self.inject(env, deadline=.25)
        _, reward, _, _, info = env.step(self.action(env,env._get_obs()))
        self.assertEqual(info['queue_expired_count'], 3)
        self.assertEqual(info['timeout_count'], 3)
        self.assertEqual(info['dropped_count'], 2)
        self.assertEqual(info['queue_waiting_count'], 0)
        self.assertEqual(info['r_queue_adjustment'], 3*cfg['RWD_TIMEOUT'])

    def test_tail_same_ue_is_preserved(self):
        cfg = self.config(); cfg['ARRIVAL_PROB'] = 0.
        env = self.env(cfg);env.reset(seed=5)
        self.inject(env, count=1)
        first = env.ues[0].task_buffer[0]
        tail = copy.deepcopy(first);tail.sfc_id='tail'
        env.ues[0].task_buffer.append(tail)
        _,_,_,_,info=env.step(self.action(env,env._get_obs()))
        self.assertEqual(env.ues[0].task_buffer[0].sfc_id, 'tail')
        self.assertEqual(info['queue_waiting_count'], 1)

    def test_overflow_at_reset_has_unique_ids_and_is_not_lost(self):
        cfg = self.config();cfg['ARRIVAL_PROB'] = 4.;cfg['QUEUE_CAPACITY_PER_UE'] = 1
        env=self.env(cfg);obs,_=env.reset(seed=737000)
        ids=[r['id'] for r in env.episode_arrivals]
        self.assertEqual(len(ids),len(set(ids)))
        initial=env._initial_overflow
        self.assertGreater(initial,0)
        _,_,_,_,info=env.step(self.action(env,obs))
        self.assertGreaterEqual(info['queue_overflow_count'],initial)

    def test_flight_crash_settles_hidden_waiting(self):
        cfg=self.config();cfg['ARRIVAL_PROB']=0.;cfg['BATTERY_CAPACITY']=.01
        env=self.env(cfg);env.reset(seed=1);self.inject(env)
        _,_,terminated,_,info=env.step(self.action(env,env._get_obs()))
        self.assertTrue(terminated)
        self.assertEqual(info['crash_failed_count'],5)
        self.assertEqual(info['queue_waiting_count'],0)

    def test_billing_crash_settles_hidden_waiting(self):
        cfg=self.config();cfg['ARRIVAL_PROB']=0.
        env=self.env(cfg);env.reset(seed=1);self.inject(env)
        original=env._bill_uav_energy
        def fail(stats):
            result=original(stats)
            for u in env.uavs:u.is_crashed=True
            result.update(uav_crashed=True,crashed_uav_ids=list(range(env.N)))
            return result
        with patch.object(env,'_bill_uav_energy',side_effect=fail):
            _,_,terminated,_,info=env.step(self.action(env,env._get_obs()))
        self.assertTrue(terminated)
        self.assertEqual(info['crash_failed_count'],5)

    def test_full_episode_task_conservation_and_action_independent_arrivals(self):
        cfg=self.config()
        refs={s:arrival_reference(cfg,s) for s in [737001,737002]}
        for persist in [False,True]:
            cfg['PERSIST_WAITING']=persist
            for policy in ['stationary_r0','track6_r4','full_state','observation_only']:
                result=run_policy(cfg,1.,policy,list(refs),refs)
                for row in result['episodes']:
                    self.assertEqual(row['steps'],40)
                    self.assertEqual(row['arrivals_sha256'],ledger_hash(refs[row['seed']]))
                    self.assertEqual(row['completed']+row['timeout']+row['dropped'],row['full_horizon_available'])

    def test_optimized_diagnostic_does_not_mutate_real_state(self):
        cfg=self.config();cfg['ARRIVAL_PROB']=0.
        env=self.env(cfg);env.reset(seed=17);self.inject(env,count=2)
        obs=env._get_obs();before=pickle.dumps(env)
        action,cost=policy_action(env,obs,'exhaustive_full_state',None)
        self.assertEqual(cost,5)
        self.assertEqual(before,pickle.dumps(env))
        ordinary=copy.deepcopy(env)
        memo={id(env.config):env.config,id(env.observation_space):env.observation_space,
              id(env.action_space):env.action_space,id(env.episode_arrivals):[]}
        optimized=copy.deepcopy(env,memo)
        self.addCleanup(ordinary.close);self.addCleanup(optimized.close)
        a=ordinary.step(action);b=optimized.step(action)
        self.assertEqual(a[1:4],b[1:4])
        for key in a[0]:np.testing.assert_array_equal(a[0][key],b[0][key])
        self.assertEqual(set(a[4]),set(b[4]))
        for key in a[4]:np.testing.assert_equal(a[4][key],b[4][key])

    def test_static_and_moving_observations_share_initial_state(self):
        cfg=self.config()
        a=QueuedSFCEnv(cfg,HotspotDynamics(speed_m_s=0));self.addCleanup(a.close)
        b=QueuedSFCEnv(cfg,HotspotDynamics(speed_m_s=1));self.addCleanup(b.close)
        oa,_=a.reset(seed=77);ob,_=b.reset(seed=77)
        for key in oa:np.testing.assert_array_equal(oa[key],ob[key])
        self.assertEqual(a.episode_arrivals,b.episode_arrivals)


if __name__ == '__main__':
    unittest.main()
