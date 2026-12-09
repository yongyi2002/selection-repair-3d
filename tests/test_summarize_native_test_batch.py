"""Native multi-condition interface tests on temporary synthetic exports only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from srepair.eval import summarize_native_test_batch as mod
from srepair.model.experiment import summarize as fixture_summary


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')


def fixture(root):
    manifest=root/'manifest.json';source=root/'native';cp=root/'checkpoint.pt'
    objects={oid:{'category':cat,'seen':seen,'targets':[{'name':'part'}],'shape':[1,3]}
             for oid,cat,seen in [('a','Chair',True),('b','Novel',False)]}
    put(manifest,{'synthetic_test':True,'objects':[{'object_id':o,'category':c['category'],'seen':c['seen'],'split':'test'} for o,c in objects.items()]})
    cfg={'seed':0,'protocol':'text','representation':'raw','transforms':['identity','power_2'],
         'steps':4000,'output_thresholds':[.1,.5,.7],'dino':'none','points':3,'coverage_threshold':.1,
         'objects':'/sealed-not-opened','manifest':str(manifest),'output':str(source),'device':'cpu','binary_threshold':.5}
    state={'format_version':1,'config':cfg,'steps_completed':4000,'manifest_sha256':mod.file_sha256(manifest),
           'output_threshold':.5,'dino_feature_scale':None,'model':{'toy':torch.zeros(1)}}
    torch.save(state,cp);checkpoint_sha=mod.file_sha256(cp)
    entry={'reason':'Synthetic fixture only','config':cfg,'config_sha256':mod.digest(cfg),
           'extra':{'checkpoint_sha256':checkpoint_sha,'manifest_sha256':mod.file_sha256(manifest),'output_threshold':.5,'no_retuning':True,'synthetic_test':True}}
    original_log=root/'original_log.jsonl';original_log.write_text(json.dumps(entry)+'\n')
    inputs={f'{oid}/{name}':'a'*64 for oid in objects for name in ['meta.json','points.npy','feat_vis.npy','raw_prompt_text_logit.npy','gt_mask_set.npy']}
    audit={'split':'test','checkpoint_sha256':checkpoint_sha,'threshold_refitted':False,'pca_refitted':False,
           'dino_feature_scale':None,'test_log_entry':entry,'files_sha256':inputs}
    put(source/'audit.json',audit);results={};hashes={}
    for condition in cfg['transforms']:
        folder=source/'test'/condition;folder.mkdir(parents=True);entries={}
        for oid,contract in objects.items():
            np.save(folder/(oid+'.npy'),np.array([[.9,.2,.1]],dtype=np.float32))
            entries[oid]={**contract,'sha256':mod.file_sha256(folder/(oid+'.npy'))}
        export={'format_version':1,'split':'test','transform':condition,'protocol':'text','evaluation_source':'real',
                'point_order':'points.npy','dtype':'float32','row_order':'meta.json/set_targets',
                'checkpoint_sha256':checkpoint_sha,'output_threshold':.5,
                'threshold_selection':'identity seen val only; frozen for all transforms/splits','config':cfg,'objects':entries}
        value=.5 if condition=='identity' else .25
        records=[{'object_id':o,'category':c['category'],'seen':c['seen'],'target_index':0,
                  'raw_prompt_target_coverage_at_0.5':.5,**dict.fromkeys(mod.METRICS,value)} for o,c in objects.items()]
        metrics={key:fixture_summary(rows) for key,rows in [('all',records),('seen',[r for r in records if r['seen']]),
                        ('unseen',[r for r in records if not r['seen']]),('low_coverage',[])]}
        results[condition]=copy.deepcopy(metrics);metrics['targets']=records
        put(folder/'config.json',export);put(folder/'metrics.json',metrics)
        hashes.update({f'test/{condition}/{name}.json':mod.file_sha256(folder/(name+'.json')) for name in ('config','metrics')})
    put(source/'results.json',results)
    item={'protocol':'text','method':'raw_repair','seed':'0','checkpoint':str(cp),'expected_checkpoint_sha256':checkpoint_sha,
          'expected_updates':4000,'checkpoint_config_sha256':mod.digest(cfg),'output_threshold':.5,
          'source_root':str(source),'audit_sha256':mod.file_sha256(source/'audit.json'),'results_sha256':mod.file_sha256(source/'results.json'),
          'source_log_path':str(original_log),'source_log_entry_sha256':mod.digest(entry),'export_json_sha256':hashes}
    receipt={'schema':'srepair_native_test_batch_v1','synthetic_test':True,
       'manifest':{'path':str(manifest),'sha256':mod.file_sha256(manifest)},
       'protocols':{'text':{'objects':objects,'input_sha256':inputs,'methods':{'raw_repair':{'seeds':['0'],
           'conditions':cfg['transforms'],'representation':'raw'}},'comparisons':[]}},'runs':[item]}
    put(root/'batch.json',receipt)
    return receipt,item


class NativeBatchTests(unittest.TestCase):
    def test_full_native_audit_without_numpy_load_or_original_objects(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);receipt,_=fixture(root)
            with patch.object(np,'load',side_effect=AssertionError('No array values may be loaded')):
                result=mod.run(root/'batch.json',root/'out','Synthetic native fixture',synthetic=True,
                               log_path=root/'stats_log.jsonl',bootstrap=20)
            self.assertTrue(result['complete']);self.assertEqual(result['verified_checkpoint_condition_cells'],2)
            self.assertFalse(result['metrics_recomputed_from_gt']);self.assertFalse(result['forward_inference_performed'])
            self.assertEqual(result['tables']['text']['power_2']['unseen']['methods']['raw_repair']['mean']['iou'],.25)

    def test_missing_condition_and_seed_relabel_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);receipt,item=fixture(root)
            bad=copy.deepcopy(receipt);bad['protocols']['text']['methods']['raw_repair']['conditions']=['identity']
            with self.assertRaisesRegex(ValueError,'complete condition list'):
                mod.audit_run(item,bad,root)
            with self.assertRaisesRegex(ValueError,'Checkpoint seed'):
                mod.audit_run(dict(item,seed='1'),receipt,root)
            (root/'native/test/power_2/metrics.json').unlink()
            with self.assertRaises(FileNotFoundError):mod.audit_run(item,receipt,root)

    def test_probability_hash_and_saved_aggregation_reject_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);receipt,item=fixture(root)
            path=root/'native/test/identity/a.npy';path.write_bytes(path.read_bytes()+b'extra')
            with self.assertRaisesRegex(ValueError,'Probability file hash'):mod.audit_run(item,receipt,root)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);receipt,item=fixture(root)
            p=root/'native/test/identity/metrics.json';value=mod.read(p);value['seen']['category_macro']['iou']=.7;put(p,value)
            item['export_json_sha256']['test/identity/metrics.json']=mod.file_sha256(p)
            with self.assertRaisesRegex(ValueError,'category macro'):mod.audit_run(item,receipt,root)

    def test_no_unmatched_raw_prompt_baseline_or_missing_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            receipt,_=fixture(Path(temp));spec=receipt['protocols']['text']
            spec['methods']['aug']={'seeds':['0'],'conditions':['identity','power_2'],'representation':'augment'}
            spec['comparisons']=[{'method':'aug','baseline':'raw_repair'}]
            with self.assertRaisesRegex(ValueError,'Missing/duplicate'):mod.validate_receipt(receipt,True,20)
            spec['methods']['raw_repair']['conditions']=['identity']
            with self.assertRaisesRegex(ValueError,'matched condition'):mod.validate_receipt(receipt,True,20)

    def test_condition_specific_seed_average_and_paired_ci(self):
        seeds=['0','1','2'];conditions=['identity','power_2']
        receipt={'protocols':{'text':{'methods':{m:{'seeds':seeds,'conditions':conditions,'representation':rep}
              for m,rep in [('raw_repair','raw'),('aug','augment')]},'comparisons':[{'method':'aug','baseline':'raw_repair'}]}}}
        data={}
        for method in ('raw_repair','aug'):
            for s in seeds:
                rows={}
                for condition in conditions:
                    value=([0.,1.,.5][int(s)] if method=='aug' else .2)*(1 if condition=='identity' else .5)
                    rows[condition]=[{'object_id':oid,'category':category,'target_id':0,'seen':seen,
                                      'metrics':dict.fromkeys(mod.METRICS,value)}
                                     for oid,category,seen in [('a','Chair',True),('b','Novel',False)]]
                data[('text',method,s)]=rows
        tables=mod.summarize(receipt,data,bootstrap=20,seed=8)
        np.testing.assert_allclose(tables['text']['identity']['seen']['paired_same_condition'][0]['paired_ci']['iou'],[.3,.3])
        np.testing.assert_allclose(tables['text']['power_2']['unseen']['paired_same_condition'][0]['paired_ci']['iou'],[.15,.15])
        self.assertEqual(tables['text']['identity']['seen']['methods']['aug']['n_seeds'],3)


if __name__=='__main__':unittest.main()
