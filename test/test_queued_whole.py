"""Mapping coverage, environment decoding and inference boundary checks."""
import copy
import itertools
import pickle
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from algos.queued_whole_deployment import whole_proposals, whole_features, WholeValueNet, WholeDeploymentPolicy
from algos.hotspot_controllers import HotspotFollower, predicted_observation
from algos.hotspot_shared_motion import geometry_from_config
from core.queued_sfc_env import QueuedSFCEnv
from core.sfc import SFC, VNF
from scripts.screen_queued_scenario import load_protocol


class WholeDeploymentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = load_protocol()[1]
        self.cfg.update(UAV_CPU_FREQ=1e9, BANDWIDTH_HZ=2e6, ARRIVAL_PROB=0.,RECORD_DEPLOYMENT=True)
        self.env = QueuedSFCEnv(self.cfg)
        self.addCleanup(self.env.close)
        self.env.reset(seed=759100)
        for i in range(2):
            self.env.ues[i].task_buffer.append(SFC(f'test{i}',i,0.,6.,
                [VNF(j,'Firewall',100000,100000,4e8) for j in range(4)]))
        self.env._refresh_candidates()
        self.obs = self.env._get_obs()
        self.g = geometry_from_config(self.cfg)

    def test_unique_coverage_and_capacity_decoding_match_environment(self):
        motion = np.zeros(4,dtype=np.float32)
        before = pickle.dumps(self.obs)
        proposals = whole_proposals(self.obs,self.g,motion)
        self.assertEqual(before,pickle.dumps(self.obs))
        choices = [tuple(a[4:].reshape(2,4,2).argmax(-1).ravel()) for a in proposals]
        self.assertEqual(len(choices),len(set(choices)))
        self.assertLessEqual(len(choices),256)
        reference = set()
        # Validate *all* raw actions against actual executed mappings, including
        # overload fallback. Every unique environment mapping must be covered.
        for mapping in itertools.product(range(2),repeat=8):
            branch = copy.deepcopy(self.env)
            try:
                a = np.full((2,4,2),-.8,dtype=np.float32)
                for (k,l),u in zip(itertools.product(range(2),range(4)),mapping): a[k,l,u]=.8
                _,_,_,_,info = branch.step(np.r_[motion,a.ravel()])
                reference.add(tuple(u for _,ue in enumerate([v[0] for v in self.env.current_cand_tasks[:2]])
                                    for u in info['detailed_mappings'][ue]))
            finally: branch.close()
        self.assertEqual(reference,set(choices))
        for a,expected in zip(proposals,choices):
            branch = copy.deepcopy(self.env)
            try:
                _,_,_,_,info = branch.step(a)
                actual = tuple(u for ue,_ in self.env.current_cand_tasks[:2] for u in info['detailed_mappings'][ue])
                self.assertEqual(expected,actual)
            finally: branch.close()

    def test_features_respect_whole_chain_and_policy_reload(self):
        follower = HotspotFollower(self.g,speed_limit=6.)
        motion = follower(self.obs)
        predicted = predicted_observation(self.obs,motion,self.g)
        proposals = whole_proposals(predicted,self.g,motion)
        x = whole_features(predicted,proposals,self.g)
        self.assertEqual(x.shape[0],len(proposals))
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(np.max(np.ptp(x,axis=0)),0.)
        torch.manual_seed(42)
        policy = WholeDeploymentPolicy(WholeValueNet(x.shape[1]),np.zeros(x.shape[1]),
                                       np.ones(x.shape[1]),self.g)
        before = pickle.dumps(self.obs)
        a,_ = policy.predict(self.obs)
        self.assertEqual(before,pickle.dumps(self.obs))
        self.assertEqual(a.shape,(20,))
        self.assertTrue(np.isfinite(a).all())
        self.assertFalse(any(isinstance(v,QueuedSFCEnv) for v in policy.__dict__.values()))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';policy.save(path)
            loaded=WholeDeploymentPolicy.load(path)
            b,_=loaded.predict(self.obs)
        np.testing.assert_array_equal(a,b)

    def test_no_task_produces_one_finite_action(self):
        for ue in self.env.ues: ue.task_buffer.clear()
        self.env._refresh_candidates()
        obs=self.env._get_obs()
        a=whole_proposals(obs,self.g,np.zeros(4,dtype=np.float32))
        self.assertEqual(a.shape,(1,20))
        self.assertTrue(np.isfinite(whole_features(obs,a,self.g)).all())


if __name__ == '__main__': unittest.main()
