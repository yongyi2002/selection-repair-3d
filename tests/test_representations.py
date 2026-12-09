import unittest
import numpy as np
import torch
from srepair.model.representations import rank_normalize, transform, random_monotone_augment
from srepair.model.networks import RepairNet

class RepresentationTests(unittest.TestCase):
    def test_ties_visible_zeros_and_missing(self):
        np.testing.assert_allclose(rank_normalize(np.array([0,0,.2,.9,1]),[1,1,1,0,1]),[.375,.375,.75,0,1])
        np.testing.assert_equal(rank_normalize(np.ones(4),np.zeros(4)),np.zeros(4))

    def test_global_monotone_invariance(self):
        p=np.array([0,0,.01,.2,.2,.5,.8,1.]);v=np.array([1,1,1,1,1,1,0,1])
        for name in ['center_0.8','scale_0.8','power_0.5','power_2','temperature_0.5','temperature_2']:
            np.testing.assert_array_equal(rank_normalize(p,v),rank_normalize(transform(p,name),v))

    def test_augmentation_preserves_visibility_order(self):
        p=np.linspace(0,1,101);v=np.ones(101);v[-1]=0
        rng=np.random.default_rng(0)
        for _ in range(100):
            q=random_monotone_augment(p,v,rng)
            self.assertEqual(q[-1],0)
            self.assertTrue(np.all(np.diff(q[:-1])>0))

    def test_rank_invariance_through_neighbors_and_network(self):
        from srepair.model.e1 import features
        from scipy.spatial import cKDTree
        rng=np.random.default_rng(7)
        x=np.zeros((31,9),dtype=np.float32)
        x[:,:3]=rng.normal(size=(31,3));x[:,3]=rng.uniform(size=31)
        x[:,4:6]=1;x[0,4:6]=0;x[0,3]=0
        nn=cKDTree(x[:,:3]).query(x[:,:3],k=16)[1]
        sample=(x,torch.zeros(31),'id','category',0,nn)
        model=RepairNet().eval()
        original=features(sample,'rank')
        for change in ['center_0.8','scale_0.8','power_2','temperature_2']:
            transformed=features(sample,'rank',change)
            torch.testing.assert_close(original,transformed,rtol=0,atol=0)
            torch.testing.assert_close(model(original[None]),model(transformed[None]),rtol=0,atol=0)

    def test_test_split_rejected_before_loading(self):
        from srepair.model.train import load
        from pathlib import Path
        with self.assertRaises(AssertionError):
            load([{'seen':True,'split':'test'}],Path('/does-not-exist'),'test')

if __name__=='__main__':unittest.main()
