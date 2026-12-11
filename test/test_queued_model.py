"""Queue feature/mask and changed-flight-time integration checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from scripts.screen_queued_scenario import load_protocol
from scripts.train_queued_short import make_model, executed_teacher_action
from core.queued_sfc_env import QueuedSFCEnv
from core.sfc import SFC, VNF
from algos.diffusion_sac_agent import DiffusionSACAgent


class QueuedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.p=json.loads(Path('conf/scenarios/queued_short_training_v1.json').read_text())
        cls.cfg=copy.deepcopy(load_protocol()[1]);cls.cfg.update(cls.p['env_overrides'])

    def model(self):
        model=make_model(self.cfg,self.p)
        self.addCleanup(model.get_env().close)
        return model

    def test_backlog_changes_core_but_preserves_mask_convention(self):
        model=self.model();obs=model.get_env().reset()
        batch,_=model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            a=model.actor.features_extractor(batch)
            changed={k:v.clone() for k,v in batch.items()}
            changed['queue_context'][:]=1.-changed['queue_context']
            b=model.actor.features_extractor(changed)
        self.assertEqual(a.shape,(1,136))
        torch.testing.assert_close(a[:,-8:],batch['mobility_bounds'],rtol=0,atol=0)
        self.assertGreater((a[:,:128]-b[:,:128]).abs().max().item(),0.)

    def test_teacher_target_reproduces_executed_capacity_fallback(self):
        cfg=copy.deepcopy(self.cfg);cfg['ARRIVAL_PROB']=0.;cfg['RECORD_DEPLOYMENT']=True
        env=QueuedSFCEnv(cfg);self.addCleanup(env.close);env.reset(seed=745101)
        for i in range(2):
            env.ues[i].task_buffer.append(SFC(f'test{i}',i,0.,6.,
                [VNF(j,'Firewall',1000,1000,4e8) for j in range(4)]))
        env._refresh_candidates();selected=[u for u,_ in env.current_cand_tasks[:2]]
        action=np.zeros(20,dtype=np.float32)
        raw=action[4:].reshape(2,4,2);raw[:,:,0]=1.;raw[:,:,1]=-1.
        clone=copy.deepcopy(env);self.addCleanup(clone.close)
        _,reward,_,_,info=env.step(action)
        target,changed=executed_teacher_action(action,selected,info,2,2,4)
        self.assertGreater(changed,0)
        _,reward2,_,_,info2=clone.step(target)
        self.assertEqual(info['detailed_mappings'],info2['detailed_mappings'])
        self.assertEqual(reward,reward2)

    def test_half_second_geometry_matches_execution_and_reload(self):
        model=self.model();env=model.get_env().envs[0].unwrapped
        obs,_=env.reset(seed=745100)
        tensors,_=model.policy.obs_to_tensor(obs)
        mobility=np.array([.6,-.2,-.3,.4],dtype=np.float32)
        with torch.no_grad():
            predicted,_=model.actor._relational_geometry(tensors,torch.as_tensor(mobility[None]))
        action=np.zeros(20,dtype=np.float32);action[:4]=mobility
        env.step(action)
        actual=np.array([u.loc for u in env.uavs])/500.
        np.testing.assert_allclose(predicted[0].numpy(),actual,atol=1e-6)
        torch.manual_seed(98)
        action1,_=model.predict(obs,deterministic=True)
        self.assertTrue(np.isfinite(action1).all())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.zip';model.save(path)
            loaded=DiffusionSACAgent.load(path,device='cpu')
            self.assertEqual(loaded.actor.mobility_dynamics['dt'],.5)
            torch.manual_seed(98)
            action2,_=loaded.predict(obs,deterministic=True)
        np.testing.assert_array_equal(action1,action2)


if __name__=='__main__':unittest.main()
