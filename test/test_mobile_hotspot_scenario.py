"""Behavioral checks for moving users, matched arrivals and safe evaluation."""
import copy
import pickle
import unittest
import numpy as np
from algos.placement_candidates import CandidateGeometry, placement_candidates
from algos.hotspot_controllers import HotspotFollower, controlled_placement_candidates
from core.mobile_hotspot_env import MobileHotspotSFCEnv, HotspotDynamics
from core.sfc_env import SFCEnv
from scripts.screen_hotspot_scenario import arrival_reference, run_policy, task_fingerprint
from test.cpu_model_eval import load_env_config


CONFIG='experiments/server_20261021/scorer_final_release/fixed_env_config.yaml'


class MobileHotspotTests(unittest.TestCase):
    def config(self,k=12):
        cfg=load_env_config(CONFIG)
        cfg['K']=k
        return cfg

    def test_paired_initial_state_and_tasks_despite_different_motion(self):
        cfg=self.config()
        before=pickle.dumps(cfg)
        static=MobileHotspotSFCEnv(config=cfg,dynamics=HotspotDynamics(speed_m_s=0))
        moving=MobileHotspotSFCEnv(config=cfg,dynamics=HotspotDynamics(speed_m_s=1.5))
        self.addCleanup(static.close)
        self.addCleanup(moving.close)
        a,_=static.reset(seed=123)
        b,_=moving.reset(seed=123)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])
        initial=np.array([u.loc for u in static.ues])
        geometry=CandidateGeometry(decision_tasks=12)
        for _ in range(5):
            self.assertEqual(task_fingerprint(static),task_fingerprint(moving))
            a,*_=static.step(placement_candidates(a,geometry)[0])
            b,*_=moving.step(placement_candidates(b,geometry)[3])
        np.testing.assert_array_equal(np.array([u.loc for u in static.ues]),initial)
        self.assertGreater(np.linalg.norm(np.array([u.loc for u in moving.ues])-initial),1)
        self.assertEqual(pickle.dumps(cfg),before)
        legacy=SFCEnv(config=load_env_config(CONFIG))
        self.addCleanup(legacy.close)
        self.assertEqual(legacy.action_space.shape,(104,))
        self.assertEqual(static.action_space.shape,(200,))

    def test_motion_bounded_reproducible_and_observation_matches_task_origin(self):
        speed=1.5
        env=MobileHotspotSFCEnv(config=self.config(),dynamics=HotspotDynamics(speed_m_s=speed))
        self.addCleanup(env.close)
        geometry=CandidateGeometry(decision_tasks=12)
        obs,_=env.reset(seed=921)
        first=pickle.dumps(obs)
        initial=np.array([u.loc for u in env.ues])
        background=env._cluster_assignment<0
        for _ in range(40):
            before=np.array([u.loc for u in env.ues])
            obs,_,terminated,truncated,_=env.step(placement_candidates(obs,geometry)[0])
            after=np.array([u.loc for u in env.ues])
            self.assertTrue(np.all(np.linalg.norm(after-before,axis=1)<=speed*env.time_slot+1e-3))
            self.assertTrue(np.all(after>=20))
            self.assertTrue(np.all(after<=480))
            np.testing.assert_array_equal(after[background],initial[background])
            offset=env.N*10+env.grid_res**2*3
            candidates=obs['state'][offset:offset+env.M*5].reshape(env.M,5)
            for i,(ue_id,_) in enumerate(env.current_cand_tasks):
                np.testing.assert_allclose(candidates[i,:2]*500,env.ues[ue_id].loc,atol=4e-5)
            self.assertEqual(set(obs),{'state','mobility_bounds','placement_context'})
            if terminated or truncated:
                break
        reset,_=env.reset(seed=921)
        self.assertEqual(pickle.dumps(reset),first)

    def test_follower_is_observation_only_finite_and_does_not_mutate_input(self):
        env=MobileHotspotSFCEnv(config=self.config(),dynamics=HotspotDynamics(speed_m_s=1))
        self.addCleanup(env.close)
        geometry=CandidateGeometry(decision_tasks=12)
        obs,_=env.reset(seed=134)
        follower=HotspotFollower(geometry,speed_limit=12)
        clone=copy.deepcopy(follower)
        before=pickle.dumps(obs)
        a=controlled_placement_candidates(obs,geometry,follower)
        b=controlled_placement_candidates(obs,geometry,clone)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(pickle.dumps(obs),before)
        self.assertEqual(a.shape,(8,200))
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.all(np.abs(a)<=1))

    def test_early_crash_keeps_full_horizon_arrival_denominator(self):
        cfg=self.config()
        cfg['BATTERY_CAPACITY']=1.
        refs={55:arrival_reference(cfg,55)}
        result=run_policy(cfg,1.,'stationary_r0',[55],refs)
        self.assertEqual(result['crash_episode_rate_pct'],100)
        self.assertEqual(result['episodes'][0]['steps'],1)
        self.assertGreater(result['totals']['full_horizon_available'],result['totals']['available'])
        self.assertEqual(result['success_rate_pct'],0)


if __name__=='__main__':
    unittest.main()
