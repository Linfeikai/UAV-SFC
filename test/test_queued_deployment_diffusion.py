"""Boundary checks for deployment diffusion inference and dataset encoding."""
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from algos.diffusion_policy_actor import _EpsilonNet
from algos.queued_deployment_diffusion import DeploymentDiffusionPolicy, state_condition, assignment_bits
from algos.queued_whole_deployment import whole_features, whole_proposals
from algos.hotspot_controllers import HotspotFollower, predicted_observation
from algos.hotspot_shared_motion import geometry_from_config
from core.queued_sfc_env import QueuedSFCEnv
from scripts.screen_queued_scenario import load_protocol


class DeploymentDiffusionTests(unittest.TestCase):
    def test_observation_only_cpu_inference_reload_and_rng(self):
        cfg = load_protocol()[1]; cfg.update(UAV_CPU_FREQ=1e9, BANDWIDTH_HZ=2e6)
        env = QueuedSFCEnv(cfg); self.addCleanup(env.close)
        obs, _ = env.reset(seed=779900); g = geometry_from_config(cfg)
        motion = HotspotFollower(g, speed_limit=6.)(obs)
        po = predicted_observation(obs, motion, g)
        proposals = whole_proposals(po, g, motion)
        full = whole_features(po, proposals, g)
        condition = state_condition(full[:1], g)
        bits, valid = assignment_bits(full)
        self.assertEqual(condition.shape, (1, 264))
        # Labels match actual proposal assignments, including padded VNFs.
        raw = proposals[:, 4:].reshape(-1, 8, 2).argmax(-1)*2-1
        np.testing.assert_array_equal(bits, raw*valid)
        policy = DeploymentDiffusionPolicy(_EpsilonNet(264, 8, hidden_dim=32),
                                          np.zeros(264), np.ones(264), g, steps=3, hidden=32)
        before = pickle.dumps(obs); rng = torch.random.get_rng_state().clone()
        with patch.object(QueuedSFCEnv, 'step', side_effect=AssertionError('Inference called env.step')):
            action, _ = policy.predict(obs)
        self.assertEqual(before, pickle.dumps(obs))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        np.testing.assert_array_equal(action[:4], motion)
        self.assertTrue(any(np.array_equal(action, p) for p in proposals))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'actor.pt'; policy.save(path)
            restored = DeploymentDiffusionPolicy.load(path)
            repeated, _ = restored.predict(obs)
        np.testing.assert_array_equal(action, repeated)

    def test_rejects_wrong_scene_feature_schema(self):
        cfg = load_protocol()[1]
        with self.assertRaises(ValueError):
            state_condition(np.zeros((1, 200)), geometry_from_config(cfg))


if __name__ == '__main__':
    unittest.main()
