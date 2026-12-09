import sys,unittest,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.scale_checks import signature,near_duplicate,pilot_gate
class ScaleTests(unittest.TestCase):
 def records(self):
  return [dict(category=str(i//5),coverage=.9,seconds=90,set_targets=2,metrics={'text':[{'iou':.4},{'iou':.3}],'click':[{'iou':.4}]},hard_prompt_collisions=[]) for i in range(30)]
 def test_incomplete_or_degenerate_prompts_stop_expansion(self):
  data=self.records();self.assertTrue(pilot_gate(data)['pass']);self.assertFalse(pilot_gate(data[:-1])['pass'])
  for x in data:x['metrics']['text']=[{'iou':0},{'iou':0}]
  self.assertFalse(pilot_gate(data)['pass'])
 def test_latency_and_failures_stop_expansion(self):
  data=self.records();self.assertFalse(pilot_gate(data,failures=10)['pass'])
  for x in data:x['seconds']=700
  self.assertFalse(pilot_gate(data)['pass'])
 def test_duplicate_under_rotation_translation_and_scale(self):
  rng=np.random.default_rng(19);p=rng.normal(size=(200,3))*[1,2,3];canonical,d=signature(p)
  angle=.7;R=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
  duplicate,_=near_duplicate(p@R*3+[5,8,-2],[dict(object_id='same',canonical=canonical,descriptor=d)])
  self.assertEqual(duplicate,'same')
if __name__=='__main__':unittest.main()
