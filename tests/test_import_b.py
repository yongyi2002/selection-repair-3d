"""Exercise B-to-C interchange using actual tiny B training artifacts."""
from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from srepair.eval.import_b import import_predictions
from srepair.eval.predictions import read_prediction
from srepair.model.configuration import ExperimentConfig
from srepair.model.experiment import run
from srepair.model.predict import predict


REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('import_b_fake', REPO/'tests/make_fake_object.py')
fake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake)


class ImportBTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.objects = self.root/'objects'
        rows = []
        for i, split in enumerate(('train', 'train', 'val', 'val')):
            oid = f'{split}_{i}'
            folder = self.objects/oid
            fake.make(folder, seed=i, n=96)
            meta = json.loads((folder/'meta.json').read_text())
            meta.update(split=split, seen=True, prompt_version='v2', training_ready=True,
                        simulator='spatial-empirical-v2.1')
            (folder/'meta.json').write_text(json.dumps(meta))
            rows.append({k: meta[k] for k in ('object_id', 'category', 'split', 'seen')})
        # These objects deliberately have no folders.
        rows.extend([{'object_id':'sealed', 'category':'chair', 'split':'test', 'seen':True},
                     {'object_id':'unseen', 'category':'guitar', 'split':'test', 'seen':False}])
        self.manifest = self.root/'manifest.json'
        self.manifest.write_text(json.dumps({'objects': rows}))
        self.cfg = ExperimentConfig(str(self.manifest), str(self.objects), str(self.root/'b'),
                                    steps=2, batch_size=2, points=96, neighbors=8,
                                    threads=1, log_every=2, output_thresholds=[0.7])
        with redirect_stdout(io.StringIO()):
            run(self.cfg)
        self.source = self.root/'b/val/identity'
        self.out = self.root/'c'

    def tearDown(self):
        self.temp.cleanup()

    def call(self, **kwargs):
        args = dict(source=self.source, objects=self.objects, manifest=self.manifest, output=self.out)
        args.update(kwargs)
        return import_predictions(**args)

    def edit_export(self, mutation):
        path = self.source/'config.json'
        value = json.loads(path.read_text())
        mutation(value)
        path.write_text(json.dumps(value))

    def test_roundtrip_preserves_scores_threshold_and_does_not_load_gt(self):
        original_load = np.load
        def guarded(path, *args, **kwargs):
            self.assertFalse(Path(path).name.startswith('gt_mask'))
            return original_load(path, *args, **kwargs)
        with patch('numpy.load', side_effect=guarded):
            result = self.call()
        self.assertEqual(result['output_threshold'], 0.7)
        self.assertFalse(result['threshold_retuned'])
        self.assertEqual(result['object_ids'], ['val_2', 'val_3'])
        for oid in result['object_ids']:
            np.testing.assert_array_equal(read_prediction(self.out/'text', self.objects/oid, 'text'),
                                          np.load(self.source/f'{oid}.npy'))
            sidecar = json.loads((self.out/'text'/f'{oid}.json').read_text())
            self.assertEqual(sidecar['frozen_output_threshold'], 0.7)
        with self.assertRaises(FileExistsError):
            self.call()

    def test_replay_output_with_relocated_paths_is_supported(self):
        with redirect_stdout(io.StringIO()):
            predict(self.root/'b/checkpoint.pt', self.root/'replay')
        result = self.call(source=self.root/'replay/val/identity', checkpoint=self.root/'b/checkpoint.pt')
        self.assertEqual(result['output_threshold'], 0.7)

    def test_two_protocols_can_share_one_method_root(self):
        self.call()
        click_cfg = replace(self.cfg, protocol='click', output=str(self.root/'b_click'))
        with redirect_stdout(io.StringIO()):
            run(click_cfg)
        result = self.call(source=self.root/'b_click/val/identity')
        self.assertEqual(result['protocol'], 'click')
        self.assertTrue((self.out/'text/import_metadata.json').exists())
        self.assertTrue((self.out/'click/import_metadata.json').exists())

    def test_test_metadata_rejected_before_weights_or_array_access(self):
        self.edit_export(lambda x: x.update(split='test'))
        with patch('torch.load', side_effect=AssertionError('Must gate before checkpoint load')):
            with self.assertRaisesRegex(ValueError, 'train/val'):
                self.call()
        self.assertFalse(self.out.exists())

    def test_reordered_points_and_changed_prompts_are_rejected(self):
        for filename in ('points.npy', 'raw_prompt_text_logit.npy'):
            path = self.objects/'val_2'/filename
            before = path.read_bytes()
            a = np.load(path)
            np.save(path, a[::-1].copy())
            with self.assertRaisesRegex(ValueError, 'input hash'):
                self.call()
            path.write_bytes(before)
        self.assertFalse(self.out.exists())

    def test_target_order_and_probability_hash_checked(self):
        path = self.source/'config.json'
        before = path.read_bytes()
        self.edit_export(lambda x: x['objects']['val_2']['targets'].reverse())
        with self.assertRaisesRegex(ValueError, 'Target order'):
            self.call()
        path.write_bytes(before)
        p = self.source/'val_2.npy'
        scores = np.load(p); scores[0, 0] = 0.99
        np.save(p, scores)
        with self.assertRaisesRegex(ValueError, 'Prediction hash'):
            self.call()

    def test_frozen_threshold_and_model_config_are_checked(self):
        path = self.source/'config.json'
        before = path.read_bytes()
        self.edit_export(lambda x: x.update(output_threshold=0.5))
        with self.assertRaisesRegex(ValueError, 'frozen checkpoint threshold'):
            self.call()
        path.write_bytes(before)
        self.edit_export(lambda x: x['config'].update(seed=99))
        with self.assertRaisesRegex(ValueError, 'configuration'):
            self.call()

    def test_checkpoint_hash_and_input_provenance_are_required(self):
        p = self.root/'b/checkpoint.pt'
        before = p.read_bytes(); p.write_bytes(before+b'changed')
        with self.assertRaisesRegex(ValueError, 'Checkpoint hash'):
            self.call()
        p.write_bytes(before)
        p = self.root/'b/audit.json'
        audit = json.loads(p.read_text()); del audit['val_files_sha256']['val_2/points.npy']
        p.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, 'Missing input provenance'):
            self.call()

    def test_manifest_and_complete_object_set_are_checked(self):
        before = self.manifest.read_bytes()
        self.manifest.write_bytes(before+b' ')
        with self.assertRaisesRegex(ValueError, 'Manifest differs'):
            self.call()
        self.manifest.write_bytes(before)
        self.edit_export(lambda x: x['objects'].pop('val_3'))
        with self.assertRaisesRegex(ValueError, 'object set'):
            self.call()

    def test_nonidentity_transform_requires_a_separate_explicit_importer(self):
        self.edit_export(lambda x: x.update(transform='power_2'))
        with self.assertRaisesRegex(ValueError, 'identity predictions only'):
            self.call()

    def test_predictions_only_requires_explicit_flag_and_marks_missing_checkpoint(self):
        with self.assertRaisesRegex(ValueError, 'Checkpoint exists'):
            self.call(predictions_only=True)
        (self.root/'b/checkpoint.pt').unlink()
        with self.assertRaises(FileNotFoundError):
            self.call()
        with patch('torch.load', side_effect=AssertionError('No missing checkpoint may be simulated')):
            result = self.call(predictions_only=True)
        self.assertEqual(result['verification_mode'], 'predictions_only')
        self.assertFalse(result['training_provenance_verified'])
        self.assertFalse(result['checkpoint_artifact_verified'])
        self.assertIsNone(result['checkpoint_sha256'])
        self.assertEqual(len(result['reported_checkpoint_sha256']), 64)
        self.assertEqual(result['missing_artifacts'], ['checkpoint.pt'])

    def test_predictions_only_still_requires_audit_and_input_hashes(self):
        (self.root/'b/checkpoint.pt').unlink()
        path = self.root/'b/audit.json'; original = path.read_bytes(); path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.call(predictions_only=True)
        path.write_bytes(original)
        path = self.objects/'val_2/points.npy'
        a = np.load(path); np.save(path, a[::-1])
        with self.assertRaisesRegex(ValueError, 'input hash'):
            self.call(predictions_only=True)
        self.assertFalse(self.out.exists())

    def test_predictions_only_rejects_inconsistent_threshold_grid(self):
        (self.root/'b/checkpoint.pt').unlink()
        path = self.root/'b/results.json'
        results = json.loads(path.read_text())
        results['threshold_selection'][0]['threshold'] = 0.5
        path.write_text(json.dumps(results))
        with self.assertRaisesRegex(ValueError, 'selection grid mismatch'):
            self.call(predictions_only=True)

    def test_predictions_only_dino_discloses_absent_pca_artifact(self):
        cfg = replace(self.cfg, dino='pca64', output=str(self.root/'b_dino'))
        with redirect_stdout(io.StringIO()):
            run(cfg)
        (self.root/'b_dino/checkpoint.pt').unlink()
        (self.root/'b_dino/pca.npz').unlink()
        result = self.call(source=self.root/'b_dino/val/identity', predictions_only=True)
        self.assertFalse(result['pca_artifact_verified'])
        self.assertEqual(result['missing_artifacts'], ['checkpoint.pt', 'pca.npz'])
        self.assertEqual(result['output_threshold'], 0.7)


if __name__ == '__main__':
    unittest.main()
