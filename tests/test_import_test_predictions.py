"""Temporary synthetic test-export fixtures; never open the sealed dataset."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from srepair.eval import import_test_predictions as importer, run_log
from srepair.eval.predictions import file_sha256, read_prediction
from srepair.model.configuration import ExperimentConfig
from srepair.model.experiment import build_model


def write(path, value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def fixture(root):
    objects=root/'objects';objects.mkdir()
    source=root/'b/test/identity';source.mkdir(parents=True)
    checkpoint=root/'checkpoint.pt';manifest=root/'manifest.json'
    rows=[];entries={};hashes={}
    for oid,seen in (('a',True),('b',False)):
        folder=objects/oid;folder.mkdir()
        meta={'object_id':oid,'category':'Known' if seen else 'Novel','seen':seen,'split':'test',
              'synthetic_test':True,'prompt_version':'v2','training_ready':True,
              'set_targets':[{'name':'leg'}],'instance_targets':[{'name':'leg','instance_id':1}]}
        write(folder/'meta.json',meta);rows.append(meta)
        values={'points.npy':np.array([[0,0,0],[0,1,0],[1,.5,0]],np.float32),
                'feat_vis.npy':np.ones(3,np.uint8),
                'gt_mask_set.npy':np.array([[1,1,0]],np.uint8),
                'raw_prompt_text_logit.npy':np.array([[.8,.6,0]],np.float32)}
        for name,value in values.items(): np.save(folder/name,value)
        for path in folder.iterdir():hashes[oid+'/'+path.name]=file_sha256(path)
        probability=np.array([[.4,.7,.1]],np.float32);np.save(source/(oid+'.npy'),probability)
        entries[oid]={'category':meta['category'],'seen':seen,'targets':meta['set_targets'],
                      'shape':[1,3],'sha256':file_sha256(source/(oid+'.npy'))}
    write(manifest,{'synthetic_test':True,'objects':rows})
    cfg=ExperimentConfig(manifest=str(manifest),objects=str(objects),output=str(root/'b'),
                         seed=2,steps=1,points=3,neighbors=2).to_dict()
    model=build_model(ExperimentConfig(**cfg))
    state={'format_version':1,'config':cfg,'model':model.state_dict(),'steps_completed':1,
           'manifest_sha256':file_sha256(manifest),'train_ids_sha256':'0'*64,'output_threshold':.3,
           'pca_sha256':None,'dino_feature_scale':None}
    torch.save(state,checkpoint);checkpoint_hash=file_sha256(checkpoint)
    logged={'reason':'SYNTHETIC original inference fixture','config':cfg,
            'config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'extra':{'synthetic_test':True,'checkpoint_sha256':checkpoint_hash,
                     'manifest_sha256':file_sha256(manifest),'output_threshold':.3}}
    exported={'format_version':1,'dtype':'float32','protocol':'text','split':'test','transform':'identity',
              'evaluation_source':'real','checkpoint_sha256':checkpoint_hash,'config':cfg,
              'output_threshold':.3,'row_order':'meta.json/set_targets','point_order':'points.npy','objects':entries}
    write(source/'config.json',exported)
    write(root/'b/audit.json',{'split':'test','threshold_refitted':False,'pca_refitted':False,
          'checkpoint_sha256':checkpoint_hash,'test_log_entry':logged,'files_sha256':hashes,'dino_feature_scale':None})
    return dict(source=source,objects=objects,manifest=manifest,output=root/'imported',checkpoint=checkpoint,
                expected_checkpoint_sha=checkpoint_hash,test_reason='SYNTHETIC bridge only',
                run_log=root/'import_log.jsonl',synthetic_test=True)


class ImportTestPredictions(unittest.TestCase):
    def test_exact_bridge_groups_seed_and_log_before_objects(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);args=fixture(root);load=np.load;read_text=Path.read_text
            def guarded_text(path,*a,**kw):
                if args['objects'] in path.parents:self.assertTrue(args['run_log'].exists())
                return read_text(path,*a,**kw)
            def guarded_array(path,*a,**kw):
                self.assertTrue(args['run_log'].exists())
                self.assertFalse(Path(path).name.startswith('gt_'))
                return load(path,*a,**kw)
            with patch.object(Path,'read_text',guarded_text),patch.object(np,'load',guarded_array):
                receipt=importer.import_predictions(**args)
            self.assertEqual(receipt['object_groups'],{'seen':['a'],'unseen':['b']})
            self.assertEqual(receipt['seed'],2);self.assertEqual(receipt['output_threshold'],.3)
            self.assertFalse(receipt['gt_arrays_loaded']);self.assertFalse(receipt['test_evaluated'])
            for oid in ('a','b'):
                np.testing.assert_array_equal(read_prediction(args['output']/'text',args['objects']/oid,'text'),
                                              np.load(args['source']/(oid+'.npy')))
            with self.assertRaises(FileExistsError):importer.import_predictions(**args)

    def test_fail_closed_when_import_log_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            args=fixture(Path(temp))
            with patch.object(run_log,'log_test_run',side_effect=OSError('log unavailable')),patch.object(np,'load') as load:
                with self.assertRaisesRegex(OSError,'log unavailable'):importer.import_predictions(**args)
            load.assert_not_called();self.assertFalse(args['output'].exists())

    def test_frozen_checkpoint_identity_and_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            args=fixture(Path(temp))
            with self.assertRaisesRegex(ValueError,'explicit frozen identity'):
                importer.import_predictions(**{**args,'expected_checkpoint_sha':'f'*64})
            export=importer.read(args['source']/'config.json');export['output_threshold']=.4
            write(args['source']/'config.json',export)
            with self.assertRaisesRegex(ValueError,'Frozen output threshold'):importer.import_predictions(**args)
            self.assertFalse(args['run_log'].exists())

    def test_point_order_input_hash_is_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            args=fixture(Path(temp));path=args['objects']/'a/points.npy'
            np.save(path,np.load(path)[::-1])
            with self.assertRaisesRegex(ValueError,'input hash mismatch'):importer.import_predictions(**args)
            self.assertTrue(args['run_log'].exists());self.assertFalse(args['output'].exists())

    def test_target_order_is_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            args=fixture(Path(temp));path=args['objects']/'a/meta.json';meta=importer.read(path)
            meta['set_targets']=[{'name':'back'}];write(path,meta)
            with self.assertRaisesRegex(ValueError,'target order'):importer.import_predictions(**args)

    def test_full_seen_unseen_prediction_set_required(self):
        with tempfile.TemporaryDirectory() as temp:
            args=fixture(Path(temp));(args['source']/'b.npy').unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete or extra'):importer.import_predictions(**args)
            self.assertFalse(args['run_log'].exists())

    def test_transform_and_synthetic_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            args=fixture(Path(temp))
            with self.assertRaisesRegex(ValueError,'synthetic markers'):
                importer.import_predictions(**{**args,'synthetic_test':False})
            export=importer.read(args['source']/'config.json');export['transform']='power_2'
            write(args['source']/'config.json',export)
            with self.assertRaisesRegex(ValueError,'identity test export'):importer.import_predictions(**args)
            self.assertFalse(args['run_log'].exists())

    def test_prediction_bytes_match_export_global_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            args=fixture(Path(temp));np.save(args['source']/'a.npy',np.ones((1,3),np.float32))
            with self.assertRaisesRegex(ValueError,'Prediction hash mismatch'):importer.import_predictions(**args)


if __name__=='__main__':unittest.main()
