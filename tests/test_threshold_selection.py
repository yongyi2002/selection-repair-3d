import copy
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from srepair.preprocess.threshold_selection import APPROVED, collisions, select, validate_rules


class ThresholdTests(unittest.TestCase):
 def setUp(self):
  ids = [str(i) for i in range(30)]
  self.r = dict(copy.deepcopy(APPROVED), pilot_ids=ids, tuning_ids=ids[:6], confirmation_ids=ids[6:],
                reference_label='v1 GPU', reference_hashes_sha256='a', decision_record_sha256='b',
                original_pilot_plan_sha256='c')
  self.ref = {x: dict(targets=3 if x=='29' else 4, hard_targets=0, near_targets=0,
                     empty_targets=0, object_iou=.3) for x in ids}
  self.c = {t: copy.deepcopy(self.ref) for t in [.25,.30,.35]}
  self.g = {t: {'pass':True} for t in self.c}
 def result(self):
  return select(self.r,self.ref,self.c,self.g)
 def test_frozen_rules_hash_and_validation(self):
  root=Path(__file__).resolve().parents[1]
  path=root/'configs/threshold_rules_v2.json'
  validate_rules(json.loads(path.read_text()))
  expected=(root/'configs/threshold_rules_v2.sha256').read_text().split()[0]
  self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),expected)
 def test_tie_chooses_lower(self):
  self.assertEqual(self.result()['selected_threshold'],.25)
 def test_A_pass_B_fail_retains_complete_v1(self):
  self.c[.25]['6']['empty_targets']=2
  result=self.result()
  self.assertTrue(result['supplementary_analysis']['empty_A']['passed'])
  self.assertFalse(result['supplementary_analysis']['empty_A']['participates_in_decision'])
  self.assertFalse(result['confirmation_passed'])
  self.assertEqual(result['outcome'],'retain_complete_v1')
  self.assertEqual(result['selected_threshold'],.25)
 def test_B_one_passes_two_fails(self):
  self.c[.25]['6']['empty_targets']=1
  self.assertTrue(self.result()['confirmation_passed'])
  self.c[.25]['6']['empty_targets']=2
  self.assertFalse(self.result()['confirmation_passed'])
 def test_tuning_empty_does_not_enter_B(self):
  self.c[.25]['0']['empty_targets']=4
  self.assertTrue(self.result()['confirmation_passed'])
  self.assertEqual(self.result()['candidates']['0.25']['confirmation']['targets'],95)
 def test_count_increase_two_passes_three_fails(self):
  for key in ('hard_targets','near_targets'):
   self.c[.25]['6'][key]=2
   self.assertTrue(self.result()['confirmation_passed'])
   self.c[.25]['6'][key]=3
   self.assertFalse(self.result()['confirmation_passed'])
   self.c[.25]['6'][key]=0
 def test_wrong_confirmation_denominator_rejected(self):
  self.ref['29']['targets']=4
  with self.assertRaises(ValueError):self.result()
 def test_candidate_target_count_mismatch_rejected(self):
  self.c[.30]['29']['targets']=4
  with self.assertRaises(ValueError):self.result()
 def test_original_gate_still_required(self):
  self.g[.25]['pass']=False
  self.assertFalse(self.result()['confirmation_passed'])
 def test_tuning_can_reject_all(self):
  for threshold in self.c:self.c[threshold]['0']['hard_targets']=1
  result=self.result()
  self.assertIsNone(result['selected_threshold'])
  self.assertEqual(result['outcome'],'retain_complete_v1')
 def test_exact_tie_boundary_not_tied(self):
  for row in self.ref.values():row['object_iou']=0.
  for threshold in self.c:
   for row in self.c[threshold].values():row['object_iou']=.005 if threshold==.30 else 0.
  self.assertEqual(self.result()['selected_threshold'],.30)
 def test_approved_rule_changes_rejected(self):
  for key,value in [('empty_B',{'scope':'all','max_count':1,'participates_in_decision':True}),
                    ('min_confirmation_near_reduction',.05),('tie_break','higher_threshold')]:
   r=copy.deepcopy(self.r);r[key]=value
   with self.assertRaises(ValueError):validate_rules(r)
 def test_collision_counts_targets_not_pairs(self):
  stats=collisions(np.zeros((3,3)),np.eye(3,dtype=bool),np.ones(3,bool))
  self.assertEqual(stats['hard_targets'],3)
  self.assertEqual(stats['near_targets'],3)
  self.assertEqual(len(stats['pairs']),3)

if __name__=='__main__':unittest.main()
