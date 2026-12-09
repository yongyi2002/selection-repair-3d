"""Aggregation preserves object independence and empty-selection failures."""
import copy
import unittest

from srepair.eval.main_comparison import EDIT_FIELDS, edit_records, seed_records
from srepair.eval.stats import summarize_runs


class MainComparisonTests(unittest.TestCase):
    def test_seed_average_keeps_original_object_count(self):
        data={s:{'repair_main':[{'object_id':o,'category':c,'target_id':'0','metrics':{'iou':v}}
                               for o,c,v in [('a','A',s/2),('b','B',1-s/2)]]}
              for s in (0,1,2)}
        result=summarize_runs(seed_records(data,'repair_main'),num_resamples=20,seed=0)
        self.assertEqual(result['n_objects'],2)
        self.assertEqual(result['n_seeds'],3)
        self.assertEqual(result['mean']['iou'],.5)

    def test_deterministic_baselines_are_not_three_independent_seeds(self):
        row={'object_id':'a','category':'A','target_id':'0','metrics':{'iou':.3}}
        data={s:{'raw':[copy.deepcopy(row)]} for s in (0,1,2)}
        result=seed_records(data,'raw')
        self.assertEqual(list(result),['deterministic'])
        data[1]['raw'][0]['metrics']['iou']=.4
        with self.assertRaises(ValueError):seed_records(data,'raw')

    def test_valid_empty_prediction_remains_in_edit_records(self):
        evaluation={k:0 for k in EDIT_FIELDS}
        evaluation.update(valid=True,empty_selection=True,success=False,completion=0,
                          failed_completion=True,target_nrmse=1,failed_target_nrmse=True)
        row={'object_id':'a','category':'A','target_id':'0','evaluation':evaluation}
        records=edit_records([row])
        self.assertEqual(len(records),1)
        self.assertEqual(records[0]['metrics']['success'],0.)
        self.assertEqual(records[0]['metrics']['empty_selection'],1.)
        row['evaluation']['valid']=False
        self.assertEqual(edit_records([row]),[])


if __name__=='__main__':unittest.main()
