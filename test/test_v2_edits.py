import unittest
import numpy as np
from scripts.screen_dynamic_sfc import PROTO,load_protocol,DynamicSFC,geometry_from_config,HotspotFollower
from algos.v2_bundle import bundle
from algos.v2_edit_generator import options,edit,fit,Proposer


class EditTests(unittest.TestCase):
    def test_training_ignores_unobserved_padding_and_nonpositive_groups(self):
        x=np.arange(12*4,dtype=np.float32).reshape(12,4)
        y=np.array([0,0,0,-1,0,-2,1,0,-1,0,2,0],np.float32)
        rows=np.array([[0,0,0,3],[1,1,6,1],[2,2,8,2]])
        data,meta=fit(dict(x=x,y=y,rows=rows),42,3)
        self.assertEqual(meta['groups'],2)
        for mode in ('diffusion','mlp'):
            model=Proposer(data,mode)
            for n in (1,2,7):
                result=model(x[:n])
                self.assertEqual(len(set(result)),min(3,n))
                self.assertTrue((result<n).all())
                np.testing.assert_array_equal(result,model(x[:n]))

    def test_legal_space_and_feature_equivalence(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        self.addCleanup(sys.path.pop,0)
        from run_v2_local import features
        _,c=load_protocol(PROTO);g=geometry_from_config(c);env=DynamicSFC(c)
        self.addCleanup(env.close);obs,_=env.reset(seed=864000);f=HotspotFollower(g,speed_limit=6.)
        for _ in range(80):
            m=f(obs);base=bundle(obs,g,m)[0][1];ids,x=options(obs,g,m,base)
            if len(ids):
                plans=[edit(base,i) for i in ids]
                np.testing.assert_allclose(x,features(obs,g,m,base,plans),atol=1e-5)
                for r in plans:
                    self.assertEqual(np.count_nonzero(r!=base),2)
                    self.assertTrue((r<=obs['support'].ravel()).all())
                    np.testing.assert_array_equal(r.reshape(25,5).sum(1),base.reshape(25,5).sum(1))
            obs,*_=env.step(np.r_[m,base])
