"""A-side simulator invariants, spatial behavior and calibration isolation."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess import simulator_v2 as s

class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.x=np.column_stack((np.linspace(0,1,200),np.zeros((200,2))))
        self.y=np.arange(200)<100;self.v=np.ones(200,bool);self.v[:10]=False
        self.template={'fn_rate':.3,'fp_rate':.2,'fn_concentration':1.,'fp_concentration':1.,'quantiles':{k:None for k in ('tp','fn','fp','tn')}}
    def test_seeded_quotas_visibility_and_dtype(self):
        a=s.simulate(self.x,self.y,self.v,self.template,np.random.default_rng(7))
        b=s.simulate(self.x,self.y,self.v,self.template,np.random.default_rng(7))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.dtype,np.float32);self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.all(a[~self.v]==0))
        self.assertEqual(int(((a<=.5)&self.y&self.v).sum()),27)
        self.assertEqual(int(((a>.5)&~self.y&self.v).sum()),20)
    def test_patch_is_spatially_contiguous(self):
        a=s.patch_selection(self.x,np.ones(200,bool),30,1.,np.random.default_rng(0))
        self.assertEqual(np.count_nonzero(np.diff(np.flatnonzero(a))!=1),0)
    def test_empty_visibility_and_full_drop(self):
        a=s.simulate(self.x,self.y,np.zeros(200,bool),self.template,np.random.default_rng(1))
        self.assertFalse(a.any())
        t={**self.template,'fn_rate':1.,'fp_rate':0.}
        a=s.simulate(self.x,self.y,self.v,t,np.random.default_rng(0));self.assertFalse((a>.5).any())
    def test_train_only_and_no_self_donor(self):
        rows=[{'object_id':o,'split':'train','seen':True,'protocol':p,'summary':self.template} for o in ('a','b') for p in ('text','click')]
        c=s.fit_records(rows)
        for i in range(20):self.assertEqual(s.choose_template(c,'text','a',np.random.default_rng(i))[1],'b')
        for split in ('val','test'):
            with self.assertRaises(ValueError):s.fit_records(rows+[{**rows[0],'split':split}])
    def test_confidence_preserves_error_class(self):
        t={**self.template,'quantiles':{k:[.5]*17 for k in ('tp','fn','fp','tn')}}
        a=s.simulate(self.x,self.y,self.v,t,np.random.default_rng(9))
        self.assertEqual(int((a>.5).sum()),83)
    def test_stable_seed(self):
        self.assertEqual(s.seed_for('a','text',0),s.seed_for('a','text',0))
        self.assertNotEqual(s.seed_for('a','text',0),s.seed_for('a','click',0))

if __name__=='__main__':unittest.main()
