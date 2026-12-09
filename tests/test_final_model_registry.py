"""Execution boundary tests; no original data, weights, training or real test."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('final_model_runner', ROOT / 'scripts/run_final_model_registry.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def metrics(value):
    return {'identity': {g: {'n_objects': 1, 'category_macro': {'iou': value},
                            'objects': {'chair': {'seen': True}}} for g in runner.METRIC_GROUPS}}


class FinalModelRegistryTests(unittest.TestCase):
    def test_every_metric_group_and_subtolerance_difference_is_reported(self):
        reference = metrics(.5)
        actual = metrics(.5 + 1e-12)
        result = runner.compare_metrics(actual, reference)
        self.assertTrue(result['all_match'])
        self.assertGreater(result['max_absolute_metric_error'], 0)
        actual['identity']['unseen']['category_macro']['iou'] = .6
        result = runner.compare_metrics(actual, reference)
        self.assertFalse(result['all_match'])
        self.assertAlmostEqual(result['max_absolute_metric_error'], .1)
        self.assertIn('unseen', result['mismatches'][0]['path'])

    def test_missing_original_condition_or_metric_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, 'Missing original condition'):
            runner.compare_metrics({}, metrics(.5))
        value = metrics(.5)
        del value['identity']['seen']['category_macro']
        with self.assertRaisesRegex(ValueError, 'Metric keys differ'):
            runner.compare_metrics(value, metrics(.5))

    def test_compatibility_uses_inference_ast_not_training_bookkeeping(self):
        source = '\n'.join(f'def {name}():\n    return 1\n' for name in runner.INFERENCE_FUNCTIONS)
        self.assertEqual(runner.inference_asts(source), runner.inference_asts(source + '\ndef train_only():\n    return 2\n'))
        self.assertNotEqual(runner.inference_asts(source), runner.inference_asts(source.replace('return 1', 'return 3', 1)))
        with self.assertRaisesRegex(ValueError, 'Incomplete inference'):
            runner.inference_asts('def infer(): return 1')

    def test_logger_provenance_is_added_and_original_restored(self):
        original = Mock(return_value={'ok': True})
        with patch.object(runner.run_log, 'log_test_run', original):
            with runner.tagged_logger({'execution_tag': 'frozen', 'execution_commit': 'abc'}, Path('/tmp/isolated.jsonl')):
                result = runner.run_log.log_test_run('intent', {'split': 'test'},
                    {'checkpoint_sha256': 'cp', 'execution_commit': 'wrong'})
            self.assertIs(runner.run_log.log_test_run, original)
        self.assertEqual(result, {'ok': True})
        self.assertEqual(original.call_args.args[2]['execution_commit'], 'abc')
        self.assertEqual(original.call_args.kwargs['log_path'], Path('/tmp/isolated.jsonl'))

    def test_test_requires_gates_before_checkpoint_or_object_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); manifest = base / 'manifest.json'; manifest.write_text('{}')
            config = base / 'execution.json'; config.write_text('{}')
            objects = base / 'objects'; objects.mkdir()
            execution = {'execution_tag': 'freeze-2026-11-28', 'execution_commit': 'abc',
                'dataset': {'manifest_path': str(manifest), 'objects_path': str(objects),
                            'manifest_sha256': runner.sha(manifest)}}
            api = SimpleNamespace(validate=Mock(return_value=execution),
                check_gates=Mock(side_effect=ValueError('gates failed')))
            with patch.object(runner, 'execution_api', return_value=api), \
                 patch.object(runner, 'registry_contract') as registry, \
                 patch.object(runner.predictor, 'predict') as prediction:
                with self.assertRaisesRegex(ValueError, 'gates failed'):
                    runner.run('test', base / 'output', config, gate_summary=base / 'gates.json')
                registry.assert_not_called(); prediction.assert_not_called()
            self.assertFalse((base / 'output').exists())

    def test_resume_rejects_modified_probabilities_or_different_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); value = folder / 'prediction'; value.write_bytes(b'original')
            binding = {'mode': 'test', 'checkpoint': 'fixed'}
            receipt = {'complete': True, 'binding': binding, 'native_output_root': str(folder),
                       'run': {'arm': 'B01'}, 'output_sha256': runner.output_hashes(folder)}
            self.assertEqual(runner.validate_completed(receipt, binding)['arm'], 'B01')
            with self.assertRaisesRegex(ValueError, 'Resume binding'):
                runner.validate_completed(receipt, {'mode': 'test', 'checkpoint': 'different'})
            value.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'outputs changed'):
                runner.validate_completed(receipt, binding)

    def test_release_inventory_is_enforced_and_synthetic_meta_is_explicit(self):
        release = {'objects': {'chair': {'points.npy': 'points', 'meta.json': 'meta'}}}
        audit = {'files_sha256': {'chair/points.npy': 'points', 'chair/meta.json': 'meta'}}
        runner.verify_input_release(audit, release)
        audit['files_sha256']['chair/points.npy'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'frozen release'):
            runner.verify_input_release(audit, release)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); (base / 'chair').mkdir()
            (base / 'chair/meta.json').write_text(json.dumps({'synthetic_test': True, 'source_meta_sha256': 'meta'}))
            audit['files_sha256'].update({'chair/points.npy': 'points', 'chair/meta.json': 'derived'})
            runner.verify_input_release(audit, release, synthetic=True, objects=base)
            (base / 'chair/meta.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'declared copy'):
                runner.verify_input_release(audit, release, synthetic=True, objects=base)

    def test_synthetic_pointsam_assets_are_complete_frozen_val_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); source = base/'original'; copied = base/'copied'
            (source/'chair').mkdir(parents=True); (copied/'chair').mkdir(parents=True)
            meta = {'object_id': 'chair', 'split': 'val', 'seen': True}
            (source/'chair/meta.json').write_text(json.dumps(meta))
            original_hash = runner.sha(source/'chair/meta.json')
            (copied/'chair/meta.json').write_text(json.dumps({**meta, 'split':'test',
                'synthetic_test':True, 'source_meta_sha256':original_hash}))
            inventory = {'objects': {'chair': {'meta.json':original_hash}}}
            for filename in runner.POINTSAM_ASSETS:
                p = source/'chair'/filename; p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(filename.encode()); inventory['objects']['chair'][filename] = runner.sha(p)
            proof = runner.enrich_synthetic_pointsam(source,copied,[{'object_id':'chair'}],inventory)
            self.assertEqual(set(proof['chair']),set(runner.POINTSAM_ASSETS))
            self.assertEqual(len(proof['chair']),11)
            for filename in runner.POINTSAM_ASSETS:
                self.assertEqual((source/'chair'/filename).read_bytes(),(copied/'chair'/filename).read_bytes())
            (source/'chair/meta.json').write_text(json.dumps({**meta,'split':'test'}))
            with self.assertRaisesRegex(ValueError,'admitted seen-val'):
                runner.enrich_synthetic_pointsam(source,copied,[{'object_id':'chair'}],inventory)


if __name__ == '__main__':
    unittest.main()
