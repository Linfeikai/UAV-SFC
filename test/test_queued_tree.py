"""Physical feature boundary and fitted CPU tree policy serialization."""
from pathlib import Path
import pickle
import tempfile
import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from algos.queued_whole_deployment import whole_proposals,whole_features
from algos.queued_whole_tree import WholeTreePolicy,physical_features
from algos.hotspot_shared_motion import geometry_from_config
from algos.hotspot_controllers import HotspotFollower,predicted_observation
from core.queued_sfc_env import QueuedSFCEnv
from scripts.screen_queued_scenario import load_protocol


class WholeTreeTests(unittest.TestCase):
    def test_fitted_policy_reload_uses_observation_only(self):
        cfg=load_protocol()[1];cfg.update(UAV_CPU_FREQ=1e9,BANDWIDTH_HZ=2e6)
        env=QueuedSFCEnv(cfg);self.addCleanup(env.close)
        obs,_=env.reset(seed=759200);g=geometry_from_config(cfg)
        motion=HotspotFollower(g,speed_limit=6.)(obs)
        po=predicted_observation(obs,motion,g)
        actions=whole_proposals(po,g,motion);full=whole_features(po,actions,g)
        x=physical_features(full,g)
        self.assertEqual(x.shape,(len(actions),126))
        # Time remaining and unrelated grid fields should not enter this
        # immediate action-value representation; physical geometry stays in it.
        changed=full.copy();changed[:,20:47]=999.;changed[:,87:90]=999.
        np.testing.assert_array_equal(physical_features(changed,g),x)
        with threadpool_limits(limits=2):
            model=HistGradientBoostingRegressor(max_iter=3,min_samples_leaf=2,early_stopping=False,random_state=42)
            model.fit(x,np.arange(len(x),dtype=float))
            p=WholeTreePolicy(model,g)
            before=pickle.dumps(obs);a,_=p.predict(obs)
            self.assertEqual(before,pickle.dumps(obs));self.assertEqual(a.shape,(20,))
            with tempfile.TemporaryDirectory() as d:
                f=Path(d)/'tree.joblib';p.save(f,training_seed=42)
                q=WholeTreePolicy.load(f);b,_=q.predict(obs)
            np.testing.assert_array_equal(a,b)


if __name__=='__main__':unittest.main()
