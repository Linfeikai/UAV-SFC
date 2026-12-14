import copy,unittest
import numpy as np
from scripts.r4_prepare import PROTO,load_protocol
from scripts.r4_gate import QueuedSFCEnv,geometry_from_config,HotspotFollower,controlled_placement_candidates,candidates,rollout


class R4Tests(unittest.TestCase):
    def test_no_edit_reproduces_registered_rule(self):
        _,cfg=load_protocol(PROTO);cfg['RECORD_DEPLOYMENT']=True
        env=QueuedSFCEnv(cfg);self.addCleanup(env.close);g=geometry_from_config(cfg)
        obs,_=env.reset(seed=830987);other=copy.deepcopy(env);self.addCleanup(other.close)
        f=HotspotFollower(g,speed_limit=6.);ref=copy.deepcopy(f)
        for _ in range(40):
            raw=controlled_placement_candidates(obs,g,ref)[4]
            actions,e,_,_=candidates(obs,g,f(obs),4)
            self.assertEqual(e[0].sum(),0);self.assertTrue((e.sum(1)<=2).all())
            obs,r,done,trunc,info=env.step(raw);_,s,_,_,decoded=other.step(actions[0])
            self.assertAlmostEqual(r,s);self.assertEqual(info.get('detailed_mappings'),decoded.get('detailed_mappings'))
            if done or trunc:break

    def test_future_rollout_reproduces_rule_and_stops_at_horizon(self):
        _,cfg=load_protocol(PROTO);env=QueuedSFCEnv(cfg);self.addCleanup(env.close)
        g=geometry_from_config(cfg);obs,_=env.reset(seed=830988);f=HotspotFollower(g,speed_limit=6.)
        rewards=[];expected=[]
        for i in range(40):
            raw=controlled_placement_candidates(obs,g,f)[4]
            y,n=rollout(env,f,g,raw);self.assertEqual(n,min(3,40-i));expected.append(y[1])
            obs,r,_,_,_=env.step(raw);rewards.append(r)
        np.testing.assert_allclose(expected,[sum(v*.95**j for j,v in enumerate(rewards[i:i+3])) for i in range(40)])
