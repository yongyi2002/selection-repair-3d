import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from srepair.preprocess.prompt_rerun import detector_identity
from srepair.preprocess.regression_stats import difference_stats,regression_pass

class ProvenanceTests(unittest.TestCase):
 def test_metadata_revision_etag_and_cache_independence(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);f=root/'model.safetensors';f.write_bytes(b'fixture');revision='a'*40
   meta=root/'.cache/huggingface/download/model.safetensors.metadata';meta.parent.mkdir(parents=True)
   etag=hashlib.sha256(f.read_bytes()).hexdigest();meta.write_text(revision+'\n'+etag+'\n123\n')
   first,verification=detector_identity(root,revision)
   self.assertEqual(verification['method'],'hf_local_dir_metadata')
   meta.write_text(revision+'\n'+etag+'\n999\n');(meta.parent/'machine.lock').touch()
   self.assertEqual(detector_identity(root,revision)[0],first)
   with self.assertRaises(ValueError):detector_identity(root,'b'*40)
   f.write_bytes(b'corrupt')
   with self.assertRaises(ValueError):detector_identity(root,revision)
 def test_missing_metadata_and_git_blob_etag(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);f=root/'config.json';f.write_bytes(b'{}');rev='a'*40
   with self.assertRaises(ValueError):detector_identity(root,rev)
   meta=root/'.cache/huggingface/download/config.json.metadata';meta.parent.mkdir(parents=True)
   meta.write_text(rev+'\n'+hashlib.sha1(b'blob 2\0{}').hexdigest()+'\n0\n')
   self.assertIn('config.json',detector_identity(root,rev)[0])
 def test_cross_backend_report_has_no_pass_gate(self):
  x=np.zeros((1,1000));y=x.copy();y[0,0]=1;gt=x.astype(bool)
  stats=difference_stats(x,y,gt)
  self.assertEqual(stats['max_probability_delta'],1)
  self.assertEqual(stats['mean_probability_delta'],.001)
  self.assertEqual(stats['p99_probability_delta'],0)
  self.assertEqual(stats['fraction_delta_gt_0_1'],.001)
  self.assertIsNone(regression_pass(stats,'descriptive',None,0))
  self.assertFalse(regression_pass(stats,'strict',0,0))
if __name__=='__main__':unittest.main()
