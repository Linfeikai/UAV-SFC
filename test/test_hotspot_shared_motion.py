"""Integration checks for the placement-only controlled-motion experiment."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from algos.hotspot_controllers import HotspotFollower, controlled_placement_candidates
from algos.hotspot_shared_motion import geometry_from_config
from algos.diffusion_sac_agent import DiffusionSACAgent
from scripts.train_hotspot_short import make_env, make_model
from test.cpu_model_eval import load_env_config

ROOT=Path(__file__).resolve().parents[1]

class SharedMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.protocol=json.loads((ROOT/'conf/scenarios/hotspot_short_training_v1.json').read_text())
        cls.cfg=load_env_config(str(ROOT/cls.protocol['reference_config']))
        cls.cfg['K']=12

    def test_wrapper_matches_baseline_motion_and_repeats_after_reset(self):
        env=make_env(self.cfg)
        self.addCleanup(env.close)
        geometry=geometry_from_config(self.cfg)
        obs,_=env.reset(seed=739200)
        reference=HotspotFollower(geometry,speed_limit=6.)
        for _ in range(8):
            action=controlled_placement_candidates(obs,geometry,reference)[0]
            np.testing.assert_allclose(action[:8],obs['shared_mobility'],atol=1e-7)
            obs,_,_,_,_=env.step(action)
        first,_=env.reset(seed=739200)
        repeated,_=env.reset(seed=739200)
        for key in first:
            np.testing.assert_array_equal(first[key],repeated[key])

    def test_actor_critic_and_reload_share_the_actual_motion(self):
        model=make_model(self.cfg,self.protocol)
        self.addCleanup(model.get_env().close)
        obs=model.get_env().reset()
        tensors,_=model.policy.obs_to_tensor(obs)
        action,_=model.predict(obs,deterministic=True)
        np.testing.assert_allclose(action[:,:8],obs['shared_mobility'],atol=1e-6)
        model.policy.set_training_mode(False)
        a=torch.tensor(action)
        b=a.clone()
        b[:,:8]=-1
        with torch.no_grad():
            for qa,qb in zip(model.critic(tensors,a),model.critic(tensors,b)):
                torch.testing.assert_close(qa,qb,rtol=0,atol=0)
            p1=model.actor.sample_placement(tensors,mobility_action=a[:,:8],deterministic=True)[0]
            p2=model.actor.sample_placement(tensors,mobility_action=b[:,:8],deterministic=True)[0]
            torch.testing.assert_close(p1,p2,rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as directory:
            model.save(Path(directory)/'model')
            loaded=DiffusionSACAgent.load(Path(directory)/'model.zip',device='cpu')
            actual,_=loaded.predict(obs,deterministic=True)
            np.testing.assert_array_equal(actual,action)

if __name__=='__main__':
    unittest.main()
