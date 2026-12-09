"""Cache-only contracts: synthetic files, no held-out inputs."""
import io,json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from srepair.edit import c_fixed_cache as c
class Cache(unittest.TestCase):
 def test_positions_member_is_not_read(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'ref.npz'
   with zipfile.ZipFile(p,'w') as z:
    z.writestr('positions.npy',b'INVALID DELIBERATELY: must never be decoded')
    for name,a in [('drags',np.tile([.1,0,0],(16,1))),('control_indices',np.array([0],np.int64))]:
     b=io.BytesIO();np.save(b,a,allow_pickle=False);z.writestr(name+'.npy',b.getvalue())
   d,i=c.read_constraints_only(p);self.assertEqual(d.shape,(16,3));self.assertEqual(i.tolist(),[0])
 def test_zero_drag_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'ref.npz';np.savez(p,drags=np.zeros((16,3)),control_indices=np.array([0]))
   with self.assertRaises(ValueError):c.read_constraints_only(p)
 def test_out_of_range_control_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'ref.npz';np.savez(p,drags=np.tile([.1,0,0],(16,1)),control_indices=np.array([2048]))
   with self.assertRaises(ValueError):c.read_constraints_only(p)
 def test_fixed_solver_output_and_controls(self):
  x=np.random.default_rng(0).normal(size=(2048,3));p=np.full(2048,.5);d=np.tile([.02,0,0],(16,1));i=np.array([0])
  y=c.solve_positions(x,p,d,i);self.assertEqual(y.shape,(16,2048,3));self.assertEqual(y.dtype,np.float64);self.assertTrue(np.array_equal(y[:,i],x[i][None]+d[:,None]))
 def test_refuse_overwrite(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'r.json';c.write_new(p,{'x':1})
   with self.assertRaises(FileExistsError):c.write_new(p,{'x':2})
 def test_no_release_stops_before_data_access(self):
  with patch.object(c,'design'),patch.object(c,'admit',side_effect=AssertionError('data access')):
   with self.assertRaises(ValueError):c.run({'confirmed_registration':False},'unused')
if __name__=='__main__':unittest.main(verbosity=2)
