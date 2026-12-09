"""Synthetic record-only tests; no held-out object arrays or checkpoints."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from srepair.eval import summarize_test_batch as batch


def receipt(synthetic=True, seeds=('0',)):
    methods={m:{'kind':'deterministic','seeds':list(seeds),'thresholds':dict.fromkeys(seeds,.5)}
             for m in ('raw','smooth16','pointsam_mask')}
    methods['model']={'kind':'learned','seeds':list(seeds),'thresholds':dict.fromkeys(seeds,.5)}
    return {'schema':'srepair_identity_test_batch_v1','synthetic_test':synthetic,'condition':'identity',
       'protocols':{'text':{'methods':methods,'baseline_thresholds':{'raw':.5,'smooth16':.5},
                           'comparisons':[{'method':'model','baseline':m} for m in methods if m!='model']}},
       'tasks':[{'protocol':'text','method':m,'seed':s} for m,c in methods.items() for s in c['seeds']]}


def mask_rows(value):
    return [{'object_id':oid,'category':cat,'target_id':'0','seen':seen,
             'metrics':{'iou':value,'precision':value,'recall':value,'tp':1,'fp':1,'num_points':3}}
            for oid,cat,seen in [('a','Chair',True),('b','Novel',False)]]


class TestBatchTests(unittest.TestCase):
    def test_missing_duplicate_seed_and_nonidentity_rejected(self):
        r=receipt(seeds=('0','1','2'));batch.check_receipt(r,synthetic=True,bootstrap=20)
        missing=copy.deepcopy(r);missing['tasks'].pop()
        with self.assertRaisesRegex(ValueError,'missing/duplicating'):batch.check_receipt(missing,synthetic=True,bootstrap=20)
        duplicate=copy.deepcopy(r);duplicate['tasks'][-1]=duplicate['tasks'][0]
        with self.assertRaisesRegex(ValueError,'missing/duplicating'):batch.check_receipt(duplicate,synthetic=True,bootstrap=20)
        with self.assertRaisesRegex(ValueError,'Only identity'):batch.check_receipt(dict(r,condition='rank'),synthetic=True,bootstrap=20)
        with self.assertRaisesRegex(ValueError,'synthetic marker'):batch.check_receipt(r,synthetic=False,bootstrap=5000)
        with self.assertRaisesRegex(ValueError,'three registered seeds'):batch.check_receipt(receipt(False),synthetic=False,bootstrap=5000)

    def test_deterministic_mismatch_is_not_averaged_away(self):
        a=mask_rows(.2);self.assertEqual(list(batch.fold_runs({'0':a,'1':copy.deepcopy(a)},'deterministic')),['deterministic'])
        with self.assertRaisesRegex(ValueError,'baseline changed'):
            batch.fold_runs({'0':a,'1':mask_rows(.3)},'deterministic')

    def test_groups_seed_mean_and_deterministic_collapse(self):
        r=receipt(seeds=('0','1','2')); admitted={}
        for task in r['tasks']:
            value=[0.,1.,.5][int(task['seed'])] if task['method']=='model' else .2
            mask=mask_rows(value);edits={}
            for cell in batch.EDIT_CELLS:
                edits[cell]=[{**{k:v for k,v in row.items() if k!='metrics'},
                    'evaluation':{'valid':True,**dict.fromkeys(batch.EDIT_FIELDS,.2),'success':False,'empty_selection':False}}
                    for row in mask]
            admitted[('text',task['method'],task['seed'])]={'mask':mask,'edits':edits,'controls':[]}
        result=batch.aggregate(r,admitted,bootstrap=25,seed=7)
        for group in ('seen','unseen'):
            model=result['text'][group]['segmentation']['model'];raw=result['text'][group]['segmentation']['raw']
            self.assertEqual(model['n_seeds'],3);self.assertEqual(raw['n_seeds'],1)
            self.assertEqual(model['n_objects'],1);self.assertEqual(model['mean']['iou'],.5)
            np.testing.assert_allclose(model['ci']['iou'],[.5,.5])
            np.testing.assert_allclose(result['text'][group]['paired_segmentation'][0]['paired_ci']['iou'],[.3,.3])

    def test_target_order_and_empty_edit_failure_checked(self):
        objects={'a':{'category':'Chair','seen':True,'identity':{'shape':[1,3]}}}
        row=mask_rows(.5)[0];self.assertEqual(batch.normalized_rows([row],objects),[row])
        with self.assertRaisesRegex(ValueError,'target index'):
            batch.normalized_rows([dict(row,target_id='1')],objects)
        edit={k:v for k,v in row.items() if k!='metrics'}
        edit['evaluation']={'valid':True,'success':True,'empty_selection':True}
        with self.assertRaisesRegex(ValueError,'Empty selection'):
            batch.normalized_rows([edit],objects,edit=True)

    def test_relabelled_training_seed_or_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); path=root/'native.json'
            document={'config':{'seed':0},'point_order':'points.npy','evaluation_source':'real',
                      'objects':{'a':{'sha256':'b'*64,'shape':[1,3]}},'transform':'identity','split':'test',
                      'protocol':'text','output_threshold':.5,'checkpoint_sha256':'a'*64}
            path.write_text(json.dumps(document));task={'seed':'1','protocol':'text','learned_binding':{
              'kind':'b_native_export','path':str(path),'sha256':batch.file_sha256(path),'expected_checkpoint_sha256':'a'*64}}
            sidecars={'a':{'prediction_sha256':'b'*64,'shape':[1,3]}}
            with self.assertRaisesRegex(ValueError,'seed/condition'):
                batch.learned_binding(task,root,True,sidecars,.5,{},'manifest')
            task['seed']='0';task['learned_binding']['expected_checkpoint_sha256']='c'*64
            with self.assertRaisesRegex(ValueError,'checkpoint binding'):
                batch.learned_binding(task,root,True,sidecars,.5,{},'manifest')

    def test_failed_statistics_log_prevents_referenced_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'batch.json';path.write_text(json.dumps(receipt()))
            with patch.object(batch.run_log,'log_test_run',side_effect=OSError('log unavailable')), \
                 patch.object(batch,'manifest_contract') as manifest,patch.object(np,'load') as arrays:
                with self.assertRaisesRegex(OSError,'log unavailable'):
                    batch.run(path,root/'out','Synthetic only',log_path=root/'log.jsonl',synthetic=True,bootstrap=20)
            manifest.assert_not_called();arrays.assert_not_called();self.assertFalse((root/'out').exists())


if __name__=='__main__':unittest.main()
