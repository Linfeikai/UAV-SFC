import unittest
import numpy as np
import torch
from algos.tri_policy import diverse_order, choose, nets


class CandidateBudget(unittest.TestCase):
    def test_overlap(self):
        edits=np.eye(36,dtype=np.float32)[:14]
        edits[1,0]=1
        self.assertEqual(diverse_order(np.arange(14,dtype=float),edits,2).tolist(),[0,2])

    def test_budget(self):
        models=nets(3,10)
        for n in (1,9,14):
            for mode in ('diffusion','diverse','mlp'):
                ids=choose(mode,np.eye(36,dtype=np.float32)[:n],torch.zeros(1,3),models,8)
                self.assertEqual(len(set(ids)),min(n,9))
                self.assertEqual(len(ids),min(n,9))
                self.assertEqual(ids[0],0)
                self.assertLess(max(ids),n)
