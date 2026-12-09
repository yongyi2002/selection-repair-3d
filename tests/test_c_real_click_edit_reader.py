"""Synthetic-only full reader contract; no real dataset/model forward."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from srepair.edit.c_input_adapter import RealClickEditObjects
class Reader(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.r=Path(self.tmp.name);self.o=self.r/'objects/o';self.o.mkdir(parents=True);self.ref=self.r/'refs/objects/o';self.ref.mkdir(parents=True)
  np.savez(self.r/'pca.npz',mean=np.zeros(384),components=np.eye(64,384))
  (self.ref/'audit.json').write_text(json.dumps({'targets':[{'target_index':0,'valid':True}]}))
  self.meta=dict(object_id='o',category='synthetic',split='edit_holdout',seen=True,instance_targets=[{}],input_protocol_version='post_freeze_click_v2_cpu');self.save_meta()
  self.arr={'points':np.random.default_rng(0).normal(size=(2048,3)).astype('float32'),'feat_vis':np.ones(2048,np.uint8),'prompt_vis_click':np.ones((1,2048),np.uint8),'gt_mask_instance':np.ones((1,2048),np.uint8),'raw_prompt_click_logit':np.full((1,2048),.5,np.float32),'dino_feat':np.zeros((2048,384),np.float32)}
  for k,v in self.arr.items():np.save(self.o/(k+'.npy'),v)
  self.runs={}
  for s in range(3):self.runs[s]=self.r/f's{s}';self.runs[s].mkdir();np.save(self.runs[s]/'o.npy',np.full((1,2048),.5,np.float32))
  self.drags=np.tile([.1,0,0],(16,1));self.controls=np.array([0]);self.reference()
 def tearDown(self):self.tmp.cleanup()
 def save_meta(self):(self.o/'meta.json').write_text(json.dumps(self.meta))
 def reference(self):np.savez(self.ref/'target_0000.npz',positions=np.tile(self.arr['points'].astype(float),(16,1,1)),drags=self.drags,control_indices=self.controls)
 def store(self,**kw):return RealClickEditObjects(self.r/'objects',self.r/'refs',self.r/'pca.npz',1.,['o'],repair_probabilities=self.runs,split='edit_holdout',allow_heldout=kw.get('allow',True))
 def test_full_valid_no_simulator_file_and_feature_widths(self):
  s=self.store();a=s.object('o');self.assertFalse((self.o/'sim_prompt_click.npy').exists());self.assertEqual(s.features('o',a['repair0'][0],self.drags[0],self.controls).shape,(2048,75));self.assertEqual(s.features('o',a['repair0'][0],self.drags[0],self.controls,np.zeros((2048,3))).shape,(2048,78));s.reference('o',0)
 def test_rejects_unreleased_heldout(self):
  with self.assertRaises(ValueError):self.store(allow=False)
 def test_rejects_wrong_protocol(self):
  self.meta['input_protocol_version']='wrong';self.save_meta()
  with self.assertRaises(ValueError):self.store().object('o')
 def test_rejects_invented_prompt_version(self):
  self.meta['prompt_version']='v2';self.save_meta()
  with self.assertRaises(ValueError):self.store().object('o')
 def test_rejects_reordered_or_wrong_shape_probabilities(self):
  np.save(self.runs[1]/'o.npy',np.zeros((2,2048),np.float32))
  with self.assertRaises(ValueError):self.store().object('o')
 def test_rejects_nonbinary_GT(self):
  np.save(self.o/'gt_mask_instance.npy',np.full((1,2048),.5))
  with self.assertRaises(ValueError):self.store().object('o')
 def test_rejects_invisible_prompt(self):
  np.save(self.o/'prompt_vis_click.npy',np.zeros((1,2048),np.uint8))
  with self.assertRaises(ValueError):self.store().object('o')
 def test_rejects_nonfinite_points(self):
  p=self.arr['points'];p[0,0]=np.nan;np.save(self.o/'points.npy',p)
  with self.assertRaises(ValueError):self.store().object('o')
 def test_rejects_bad_control_index(self):
  self.controls=np.array([2048]);self.reference()
  with self.assertRaises(ValueError):self.store().reference('o',0)
 def test_rejects_zero_drag(self):
  self.drags[0]=0;self.reference()
  with self.assertRaises(ValueError):self.store().reference('o',0)
if __name__=='__main__':unittest.main(verbosity=2)
