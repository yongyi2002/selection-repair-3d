import unittest
import numpy as np
from scipy.sparse import csr_matrix
from types import SimpleNamespace
from reference import constraints,generate_target,Graph

class Rules(unittest.TestCase):
    def test_empty_mask_anchors_noncontrols(self):
        p=np.array([[0.,0,0],[1,0,0],[2,0,0]])
        h,a,c=constraints(p,np.zeros(3,bool),[0,0],1)
        np.testing.assert_array_equal(a,[False,True,True]);self.assertEqual(c.sum(),1)
    def test_distance_excludes_offtarget_control(self):
        p=np.array([[0.,0,0],[1,0,0],[1.05,0,0]])
        h,a,c=constraints(p,np.array([1,0,0],bool),[1],1)
        self.assertTrue(a[2]);self.assertTrue(h[1])
    def test_empty_anchor_invalid(self):
        g=Graph(np.random.default_rng(0).normal(size=(20,3)))
        v,info=generate_target(g,np.ones(20,bool),[0],1)
        self.assertIsNone(v);self.assertIn('empty_anchor_set',info['reasons'])
    def test_unconstrained_component_invalid(self):
        p=np.array([[0.,0,0],[.1,0,0],[1,0,0]])
        g=SimpleNamespace(p=p,L=csr_matrix((3,3)))
        v,info=generate_target(g,np.array([1,0,0],bool),[0],1)
        self.assertIsNone(v);self.assertEqual(info['unconstrained_components'],[1])
    def test_failure_discards_all_drags(self):
        g=Graph(np.random.default_rng(3).normal(size=(20,3)));m=np.zeros(20,bool);m[0]=1
        calls=[]
        def broken(*args):
            calls.append(1)
            if len(calls)==3: return np.full_like(g.p,np.nan)
            return g.p.copy()
        v,info=generate_target(g,m,[0],1,broken)
        self.assertIsNone(v);self.assertEqual(info['completed_solves_discarded'],2)
    def test_exact_constraints_and_duplicate_controls(self):
        g=Graph(np.random.default_rng(4).normal(size=(20,3)));m=np.zeros(20,bool);m[:2]=1
        v,info=generate_target(g,m,[0,0],2)
        self.assertTrue(info['valid']);self.assertEqual(v['positions'].shape,(16,20,3))
        self.assertEqual(info['distinct_controls'],[0]);self.assertLess(info['control_max_error'],1e-12)
        self.assertEqual(info['anchor_max_displacement'],0)
if __name__=='__main__': unittest.main()
