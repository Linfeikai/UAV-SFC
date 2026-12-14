import unittest
import itertools
import numpy as np
import torch
from algos.queued_residual import shortlist,network


class EditTests(unittest.TestCase):
    def test_same_score_budget_and_valid_local_edits(self):
        e=np.array(list(itertools.product((0,1),repeat=8)),dtype=np.float32)
        c=np.zeros((1,264),dtype=np.float32)
        p=dict(hidden=32,budget=8,steps=5)
        net=network(p); state=torch.get_rng_state()
        for mode in ['nearest','random','diffusion','mlp']:
            ids=shortlist(mode,e,c,p,net)
            self.assertEqual(ids[0],0)
            self.assertEqual(len(set(ids)),9)
            self.assertTrue(np.all(e[ids].sum(1)<=2))
            if mode=='nearest': self.assertEqual(e[ids].sum(),8)
            np.testing.assert_array_equal(ids,shortlist(mode,e,c,p,net))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertEqual(len(shortlist('all_local',e,c,p)),37)
        self.assertEqual(len(shortlist('full_tree',e,c,p)),256)

    def test_no_action_and_scarce_candidates(self):
        p=dict(budget=8)
        for n in (1,4):
            e=np.zeros((n,8)); e[1:]=np.eye(8)[:n-1]
            for mode in ['nearest','random','diffusion','mlp']:
                np.testing.assert_array_equal(shortlist(mode,e,None,p),np.arange(n))
