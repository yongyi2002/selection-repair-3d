import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.text_candidates import keep_non_enclosing,candidate_maps
class Tests(unittest.TestCase):
 def test_nested_box_removed_but_disjoint_small_parts_retained(self):
  boxes=[[0,0,20,20],[1,1,4,4],[10,10,14,14]]
  np.testing.assert_array_equal(keep_non_enclosing(boxes),[False,True,True])
  self.assertEqual(keep_non_enclosing([]).size,0)
 def test_equal_boxes_do_not_remove_everything(self):
  np.testing.assert_array_equal(keep_non_enclosing([[0,0,2,2],[0,0,2,2]]),[True,True])
 def test_spill_penalty_and_clip(self):
  p=np.ones((3,8,8))*.9;p[1]=0;p[1,2:4,2:4]=.9;p[2]=0
  maps,info=candidate_maps(p,[.95,.9,.1],[2,2,4,4])
  self.assertEqual(info['quality'],0);self.assertEqual(info['consistent'],1)
  self.assertEqual(int((maps['clipped']>.5).sum()),4)
if __name__=='__main__':unittest.main()
