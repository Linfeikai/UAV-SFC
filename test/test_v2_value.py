import unittest
import numpy as np
import torch
from scripts.v2_value import PROTO,load_protocol,DynamicSFC,geometry_from_config,HotspotFollower,action,bundle
from algos.v2_value_policy import Selector,networks


class TestValue(unittest.TestCase):
    def test_valid_joint_plans_and_reference_replay(self):
        _,cfg=load_protocol(PROTO);g=geometry_from_config(cfg);env=DynamicSFC(cfg)
        self.addCleanup(env.close);obs,_=env.reset(seed=843999);f=HotspotFollower(g,speed_limit=6.)
        for _ in range(80):
            m=f(obs);r,x,ctx=bundle(obs,g,m);a=action(obs,g,'track_sticky',lambda _:m)
            np.testing.assert_array_equal(r[0],a[10:]);v=r.reshape(-1,5,5,5)
            self.assertTrue((v<=obs['support']).all());self.assertTrue(np.isfinite(x).all())
            self.assertTrue((v.sum(-1)==obs['support'].any(-1)).all());obs,*_=env.step(a)

    def test_tied_scores_keep_default_even_with_duplicates(self):
        nets=networks(9)
        for param in nets['six'].parameters():param.data.zero_()
        stats={'ctx':(0.,1.),'x':(0.,1.)}
        r=np.eye(10,125,dtype=np.float32);x=np.zeros((10,44),np.float32);ctx=np.zeros(240,np.float32)
        for mode in ('mlp','diffusion'):
            for anchor in (0,1):
                sel=Selector(nets,stats,mode,'six',3,anchor)
                self.assertEqual(sel(r,x,ctx),anchor)
                self.assertEqual(sel(r*0,x,ctx),anchor)
                self.assertEqual(sel.sizes,[4,1])
