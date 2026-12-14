import unittest
import numpy as np
import torch
from algos.tri_policy import choose,nets
from algos.tri_edits import candidates,decode
from algos.hotspot_shared_motion import geometry_from_config
from algos.hotspot_controllers import HotspotFollower
from core.queued_sfc_env import QueuedSFCEnv
from scripts.tri_rules import load_protocol,PROTO


class TriTests(unittest.TestCase):
    def test_original_and_bounded_edits(self):
        _,cfg=load_protocol(PROTO);env=QueuedSFCEnv(cfg);self.addCleanup(env.close)
        g=geometry_from_config(cfg);f=HotspotFollower(g,speed_limit=6.)
        obs,_=env.reset(seed=820900);seen=False
        for _ in range(12):
            motion=f(obs);a,e,x,c=candidates(obs,g,motion)
            self.assertEqual(a.shape,(len(e),42));self.assertLessEqual(len(a),289)
            self.assertTrue((a[:,:6]==motion).all());self.assertEqual(len(np.unique(a,axis=0)),len(a))
            m=a[:,6:].reshape(-1,12,3).argmax(-1)
            np.testing.assert_array_equal(e.sum(1),(m!=m[0]).sum(1))
            self.assertTrue((e.sum(1)<=2).all())
            if len(a)>9:
                seen=True;models=nets(len(c),2*x.shape[1]);t=torch.from_numpy(c[None]);rng=torch.get_rng_state()
                for mode in ['mlp','diffusion','random','nearest']:
                    ids=choose(mode,e,t,models,8);self.assertEqual(ids[0],0);self.assertEqual(len(set(ids)),9)
                    np.testing.assert_array_equal(ids,choose(mode,e,t,models,8))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()));break
            obs,*_=env.step(a[0])
        self.assertTrue(seen)

    def test_fallback_skips_full_uav(self):
        c=np.array([[.75,.1,.2,1],[.5,.1,.2,1]])
        np.testing.assert_array_equal(decode(np.array([[0,0],[0,1]]),c),[[0,2],[0,1]])
