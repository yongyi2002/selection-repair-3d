import unittest
from pathlib import Path
import numpy as np
import torch
from srepair.baselines.smoothing import smooth_visible
from srepair.model.dino_smoke import pca_fit,DinoRepairNet

class PreAwsTests(unittest.TestCase):
    def test_smoothing_excludes_unknown(self):
        p=np.array([1.,0.,0.]);v=np.array([1,0,0]);nn=np.array([[0,1],[0,2],[1,2]])
        np.testing.assert_array_equal(smooth_visible(p,v,nn),[1,1,0])
    def test_pca_rejects_validation_before_file_read(self):
        with self.assertRaises(ValueError):pca_fit([{'split':'val','seen':True}],Path('/not-real'))
    def test_dino_initial_residual_is_identity(self):
        x=torch.randn(1,7,73);x[:,:,3]=torch.linspace(0,1,7)
        model=DinoRepairNet()
        torch.testing.assert_close(model(x).sigmoid(),x[:,:,3].clamp(.01,.99))

if __name__=='__main__':unittest.main()
