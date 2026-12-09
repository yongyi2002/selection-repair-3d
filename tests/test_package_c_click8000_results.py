"""Offline audit gates for the 8000-update evidence package."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import package_c_click8000_results as p


def fixture():
    rows=[]
    for arm in p.ARMS:
        for seed in range(3):
            rows.append({'run_id':f'{arm}__seed{seed}','arm':arm,'seed':seed,'updates':8000,
                'checkpoint_loaded_weights_only':True,'prediction_sha256':{str(i):'a'*64 for i in range(55)},
                'independent_gt_recomputation':{'verified':True,'test_arrays_read':False,
                    'threshold_scan':[{'threshold':x} for x in [.1,.2,.3,.4,.5,.6,.7]]},
                'replay':{'strict_checkpoint_load_and_inference':True,'objects':55,
                    'threshold_refitted':False,'pca_refitted':False,'inputs_match_original_audit':True}})
    audit={'schema':'c_click8000_independent_audit_v1','study_complete':True,'expected_full_runs':15,
        'completed_full_runs':15,'all_fifteen_checkpoints_replayed':True,'replayed_arrays':825,
        'source_commit':p.SOURCE_COMMIT,'test_arrays_read':False,'final_test_arrays_read':False,
        'training_repeated':False,'runs':rows}
    status={'study_complete':True,'completed_full_runs':15,'expected_full_runs':15,'test_arrays_read':False}
    return audit,status


class Click8000PackageTests(unittest.TestCase):
    def test_complete_15_run_825_array_audit_admitted(self):
        audit,status=fixture()
        self.assertEqual(len(p.validate_complete(audit,status)),15)

    def test_partial_or_wrong_source_rejected(self):
        audit,status=fixture()
        for field,value in [('study_complete',False),('completed_full_runs',14),('replayed_arrays',824),
                            ('all_fifteen_checkpoints_replayed',False),('source_commit','wrong')]:
            bad=copy.deepcopy(audit);bad[field]=value
            with self.assertRaises(ValueError):p.validate_complete(bad,status)
        badstatus=dict(status,study_complete=False)
        with self.assertRaises(ValueError):p.validate_complete(audit,badstatus)

    def test_missing_duplicate_or_nonfrozen_run_rejected(self):
        audit,status=fixture()
        for change in ('duplicate','checkpoint','threshold','replay'):
            bad=copy.deepcopy(audit)
            if change=='duplicate':bad['runs'][1]=bad['runs'][0]
            elif change=='checkpoint':bad['runs'][0]['checkpoint_loaded_weights_only']=False
            elif change=='threshold':bad['runs'][0]['independent_gt_recomputation']['threshold_scan'].pop()
            else:bad['runs'][0]['replay']['threshold_refitted']=True
            with self.assertRaises(ValueError):p.validate_complete(bad,status)


if __name__=='__main__':unittest.main()
