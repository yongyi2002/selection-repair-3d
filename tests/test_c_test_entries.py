"""Only temporary synthetic objects exercise the explicit C test entry points."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from srepair.eval import evaluate, run_log
from srepair.eval.predictions import write_prediction
from srepair.eval.test_access import log_test_access
from srepair.baselines import pointsam_predict


def toy(root, oid, seen, *, marked=True):
    folder = root / oid
    folder.mkdir()
    meta = {'object_id': oid, 'category': 'Chair' if seen else 'Novel', 'split': 'test',
            'seen': seen, 'synthetic_test': marked, 'training_ready': True,
            'set_targets': [{'name': 'leg'}], 'instance_targets': [{'instance_id': 3, 'name': 'leg'}]}
    (folder/'meta.json').write_text(json.dumps(meta))
    points = np.array([[0, 0, 0], [0, 1, 0], [1, .5, 0]], dtype=np.float32)
    np.save(folder/'points.npy', points)
    np.save(folder/'feat_vis.npy', np.ones(3, dtype=np.uint8))
    np.save(folder/'prompt_vis_click.npy', np.ones((1, 3), dtype=np.uint8))
    for protocol, name in (('text', 'set'), ('click', 'instance')):
        np.save(folder/f'gt_mask_{name}.npy', np.array([[1, 1, 0]], dtype=np.uint8))
        np.save(folder/f'raw_prompt_{protocol}_logit.npy',
                np.array([[1, 1, 0]] if seen else [[0, 0, 0]], dtype=np.float32))
    (folder/'clicks.json').write_text(json.dumps({'instances': [{'instance_id': 3, 'views': [0],
        'per_view': [{'view': 0, 'clicks': [{'xyz': [0, 1, 0]}]}]}]}))
    return folder


class FakeBackend:
    info = {'backend': 'synthetic fake backend; no model weights loaded'}

    def encode(self, xyz, rgb):
        self.xyz = xyz

    def predict(self, xyz, labels, mask):
        return np.array([[[-1, 1, -1], [1, -1, 1]]]), np.array([[.9, .1]])


class CTestEntries(unittest.TestCase):
    def test_evaluator_requires_reason_before_discovery_or_arrays(self):
        with patch.object(evaluate, 'discover_objects') as discover, patch.object(np, 'load') as arrays:
            with self.assertRaisesRegex(ValueError, 'test-reason'):
                evaluate.main(['--objects', '/not-opened', '--output', '/not-written', '--split', 'test'])
        discover.assert_not_called(); arrays.assert_not_called()

    def test_log_failure_stops_before_discovery_or_arrays(self):
        with patch.object(run_log, 'log_test_run', side_effect=OSError('log unavailable')), \
             patch.object(evaluate, 'discover_objects') as discover, patch.object(np, 'load') as arrays:
            with self.assertRaisesRegex(OSError, 'log unavailable'):
                evaluate.main(['--objects', '/not-opened', '--output', '/not-written', '--split', 'test',
                               '--test-reason', 'frozen plan'])
        discover.assert_not_called(); arrays.assert_not_called()

    def test_synthetic_evaluation_logs_before_metadata_and_separates_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); objects=root/'objects'; objects.mkdir()
            for oid, seen in (('seen', True), ('unseen', False)):
                folder=toy(objects, oid, seen)
                for protocol in ('text','click'):
                    write_prediction(root/'model'/protocol,folder,protocol,np.array([[.6,.6,.4]],dtype=np.float32))
            log=root/'synthetic_log.jsonl'; output=root/'out'
            read_text=Path.read_text
            metadata_reads=[]
            def guarded_read(path,*args,**kwargs):
                if path.name=='meta.json' and objects in path.parents:
                    self.assertTrue(log.exists(), 'test metadata opened before the intent log')
                    metadata_reads.append(str(path))
                return read_text(path,*args,**kwargs)
            with patch.object(Path,'read_text',guarded_read):
                evaluate.main(['--objects',str(objects),'--output',str(output),'--split','test',
                               '--test-reason','SYNTHETIC rehearsal only','--synthetic-test','--run-log',str(log),
                               '--bootstrap','20','--edits','--prediction',f'learned={root/"model"}',
                               '--method-threshold','learned=.7'])
            self.assertTrue(metadata_reads)
            entry=json.loads(log.read_text())
            self.assertTrue(entry['extra']['synthetic_test'])
            self.assertEqual(entry['config']['method_thresholds']['learned'],.7)
            self.assertEqual(entry['config']['split'],'test')
            status=json.loads((output/'status.json').read_text())
            self.assertFalse(status['test_evaluated']); self.assertTrue(status['test_split_executed'])
            for protocol in ('text','click'):
                summary=json.loads((output/protocol/'summary.json').read_text())
                self.assertEqual(set(summary),{'seen','unseen'})
                self.assertEqual(summary['seen']['raw']['mean']['iou'],1.)
                self.assertEqual(summary['unseen']['raw']['mean']['iou'],0.)
                self.assertEqual(summary['unseen']['raw']['n_objects'],1)
                edits=json.loads((output/protocol/'edit_summary.json').read_text())
                self.assertEqual(edits['unseen']['raw/stretch/hard']['summary']['mean']['empty_selection'],1.)
                self.assertEqual(edits['unseen']['raw/stretch/hard']['summary']['mean']['success'],0.)
                self.assertEqual(edits['seen']['learned/stretch/hard']['summary']['mean']['completion'],0.)
                controls=json.loads((output/protocol/'gt_edit_controls.json').read_text())
                self.assertTrue(all(r['evaluation']['success'] for r in controls))
                self.assertEqual({r['seen'] for r in controls},{False,True})

    def test_unlogged_discovery_and_unmarked_synthetic_arrays_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); objects=root/'objects';objects.mkdir();toy(objects,'unmarked',True,marked=False)
            with self.assertRaisesRegex(ValueError,'recorded test run'):
                evaluate.discover_objects(objects,'test')
            with patch.object(np,'load') as arrays:
                with self.assertRaisesRegex(ValueError,'explicitly marked synthetic'):
                    evaluate.main(['--objects',str(objects),'--output',str(root/'out'),'--split','test',
                                   '--test-reason','SYNTHETIC','--synthetic-test','--run-log',str(root/'log')])
            arrays.assert_not_called()

    def test_logged_context_cannot_switch_object_roots(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            access=log_test_access(root/'one','SYNTHETIC',{'entry_point':'test','split':'test'},
                                   log_path=root/'log',synthetic=True)
            with self.assertRaisesRegex(ValueError,'different object root'):
                evaluate.discover_objects(root/'two','test',test_access=access)
            with self.assertRaisesRegex(ValueError,'isolated --run-log'):
                log_test_access(root,'SYNTHETIC',{'entry_point':'test','split':'test'},synthetic=True)

    def test_synthetic_objects_cannot_be_labeled_real_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); objects=root/'objects'; objects.mkdir();toy(objects,'synthetic',True)
            with patch.object(np,'load') as arrays:
                with self.assertRaisesRegex(ValueError,'cannot label them final-test evidence'):
                    evaluate.main(['--objects',str(objects),'--output',str(root/'out'),'--split','test',
                                   '--test-reason','Synthetic rejection check only','--run-log',str(root/'log')])
            arrays.assert_not_called()

    def test_pointsam_test_cannot_silently_use_a_pilot_limit(self):
        with patch.object(pointsam_predict,'train_pilot_folders') as discover:
            with self.assertRaisesRegex(ValueError,'complete registered test split'):
                pointsam_predict.main(['--data','/not-opened','--out','/not-written','--source','/unused',
                                       '--checkpoint','/unused','--split','test','--limit','10'])
        discover.assert_not_called()

    def test_pointsam_requires_manifest_before_discovery(self):
        with patch.object(pointsam_predict,'train_pilot_folders') as discover:
            with self.assertRaisesRegex(ValueError,'requires --manifest'):
                pointsam_predict.main(['--data','/not-opened','--out','/not-written','--source','/unused',
                                       '--checkpoint','/unused','--split','test','--test-reason','fixture only'])
        discover.assert_not_called()

    def test_pointsam_rejects_incomplete_manifest_set_before_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);objects=root/'objects';objects.mkdir();folder=toy(objects,'seen',True)
            manifest=root/'manifest.json'
            first=json.loads((folder/'meta.json').read_text())
            second={**first,'object_id':'missing','seen':False,'category':'Novel'}
            manifest.write_text(json.dumps({'synthetic_test':True,'objects':[first,second]}))
            checkpoint=root/'checkpoint';checkpoint.write_bytes(b'fixture')
            with patch.object(pointsam_predict,'OfficialPointSamBackend') as backend,patch.object(np,'load') as arrays:
                with self.assertRaisesRegex(ValueError,'differ from the fixed manifest'):
                    pointsam_predict.main(['--data',str(objects),'--out',str(root/'out'),'--source',str(root),
                                           '--checkpoint',str(checkpoint),'--split','test','--manifest',str(manifest),
                                           '--test-reason','SYNTHETIC','--synthetic-test','--run-log',str(root/'log')])
            backend.assert_not_called();arrays.assert_not_called()

    def test_pointsam_requires_reason_before_backend_and_arrays(self):
        with patch.object(pointsam_predict,'OfficialPointSamBackend') as backend, patch.object(np,'load') as arrays:
            with self.assertRaisesRegex(ValueError,'test-reason'):
                pointsam_predict.main(['--data','/not-opened','--out','/not-written','--source','/unused',
                                       '--checkpoint','/unused','--split','test'])
            with self.assertRaisesRegex(ValueError,'recorded test run'):
                pointsam_predict.predict_object(Path('/not-opened/toy'),Path('/unused'),backend,split='test')
        backend.assert_not_called(); arrays.assert_not_called()

    def test_pointsam_synthetic_seen_and_unseen_without_gt(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); objects=root/'objects'; objects.mkdir()
            for oid,seen in (('seen',True),('unseen',False)): toy(objects,oid,seen)
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps({'synthetic_test':True,
                'objects':[json.loads((objects/oid/'meta.json').read_text()) for oid in ('seen','unseen')]}))
            checkpoint=root/'placeholder';checkpoint.write_bytes(b'not a real checkpoint')
            log=root/'synthetic_log.jsonl';output=root/'out';read_text=Path.read_text;array_load=np.load
            def guarded_read(path,*args,**kwargs):
                if path.name=='meta.json' and objects in path.parents:
                    self.assertTrue(log.exists(), 'Point-SAM metadata opened before log')
                return read_text(path,*args,**kwargs)
            def guarded_array(path,*args,**kwargs):
                self.assertFalse(Path(path).name.startswith('gt_'),'Point-SAM loaded GT')
                self.assertTrue(log.exists())
                return array_load(path,*args,**kwargs)
            with patch.object(pointsam_predict,'OfficialPointSamBackend',return_value=FakeBackend()), \
                 patch.object(Path,'read_text',guarded_read),patch.object(np,'load',guarded_array):
                pointsam_predict.main(['--data',str(objects),'--out',str(output),'--source',str(root),
                                       '--checkpoint',str(checkpoint),'--split','test','--neutral-rgb',
                                       '--manifest',str(manifest),
                                       '--test-reason','SYNTHETIC fake backend only','--synthetic-test','--run-log',str(log)])
            summary=json.loads((output/'summary.json').read_text())
            self.assertEqual(json.loads(log.read_text())['config']['limit'],0)
            self.assertEqual(summary['completed_objects'],2)
            self.assertFalse(summary['GT_read']);self.assertFalse(summary['real_test_inputs_read'])
            self.assertTrue(summary['complete_registered_test_split'])
            self.assertEqual(summary['groups']['seen']['completed_objects'],1)
            self.assertEqual(summary['groups']['unseen']['completed_objects'],1)
            for group in ('seen','unseen'):
                self.assertTrue((output/'predictions/mask/click'/f'{group}.npy').exists())


if __name__=='__main__':
    unittest.main()
