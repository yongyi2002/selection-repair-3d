import unittest
import numpy as np
import torch
from srepair.model.diagnose import altered
from srepair.model.e1 import features

class DiagnosticTests(unittest.TestCase):
    def test_controls_rebuild_prompt_statistics_and_keep_geometry(self):
        x=np.ones((4,9),dtype=np.float32);x[0,4]=0
        y=torch.tensor([1.,0.,1.,0.]);nn=np.tile(np.arange(4),(4,1))
        s=(x,y,'object','category',0,nn)
        for kind,expected in [('zero',np.zeros(4)),('oracle_visible',np.array([0.,0.,1.,0.]))]:
            control=altered([s],kind)[0];actual=features(control,'raw').numpy()
            np.testing.assert_array_equal(actual[:,3],expected)
            np.testing.assert_array_equal(actual[:,6],np.full(4,expected.mean()))
            np.testing.assert_array_equal(actual[:,:3],x[:,:3])
            np.testing.assert_array_equal(actual[:,4:6],x[:,4:6])
            np.testing.assert_array_equal(x,np.array([[1,1,1,1,0,1,1,1,1]]+[[1]*9]*3,dtype=np.float32))

if __name__=='__main__':unittest.main()
