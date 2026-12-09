"""Final downstream protocol/bridge/statistics checks on synthetic fixtures only."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('final_downstream', ROOT / 'scripts/run_final_downstream.py')
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
from srepair.eval.evaluate import main as evaluate
from srepair.eval.predictions import write_prediction
from srepair.model.configuration import ExperimentConfig
from srepair.model.experiment import build_model


def fixture_native(mode='val'):
    rows = [{'object_id': f'object_{i}', 'category': 'Chair', 'split': 'val', 'seen': True} for i in range(55)]
    runs = [{'arm': 'B01' if p == 'text' else 'B02', 'protocol': p, 'seed': s, 'split': 'val',
             'checkpoint_sha256': str(s) * 64, 'original_checkpoint_sha256': str(s) * 64,
             'transforms': ['identity']} for p in runner.PROTOCOLS for s in range(3)]
    return {'mode': mode, 'complete': True, 'checkpoint_count': 57, 'condition_cells': 249, 'object_rows': rows, 'runs': runs}


class FinalDownstreamTests(unittest.TestCase):
    def test_production_requires_rehearsal_gates_before_any_downstream_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); native = fixture_native('test')
            native['object_rows'] = [{'object_id': f'object_{i}', 'category': 'Chair' if i < 55 else 'Bed',
                                     'split': 'test', 'seen': i < 55} for i in range(155)]
            for r in native['runs']: r['split'] = 'test'
            native.update(execution_tag='freeze-2026-11-28', execution_commit='a' * 40,
                          execution_config_sha256='b' * 64)
            runner.write(root / 'native.json', native)
            fake = SimpleNamespace(validate=lambda *a, **k: {'execution_tag': native['execution_tag'],
                'execution_commit': native['execution_commit'], 'config_sha256': native['execution_config_sha256']})
            with (mock.patch.object(runner, 'module', return_value=fake),
                  mock.patch.object(runner, 'binding') as binding,
                  mock.patch.object(runner, 'command') as command):
                with self.assertRaisesRegex(ValueError, 'both rehearsal gates'):
                    runner.run(root / 'native.json', root / 'out', root / 'execution.json')
                binding.assert_not_called(); command.assert_not_called()
            self.assertFalse((root / 'out').exists())

    def test_native_contract_preserves_full_population_seeds_and_true_split(self):
        source = fixture_native(); self.assertEqual(len(runner.native_contract(source)), 6)
        for mutate in (
            lambda s: s['object_rows'].pop(),
            lambda s: s['object_rows'][0].update(seen=False),
            lambda s: s['object_rows'][0].update(object_id='../escape'),
            lambda s: s['runs'].pop(),
            lambda s: s['runs'][0].update(checkpoint_sha256='f' * 64),
        ):
            value = copy.deepcopy(source); mutate(value)
            with self.assertRaises(ValueError): runner.native_contract(value)

    def build_bridge(self, root):
        """Random untrained weights and fully fabricated val data, no project inputs."""
        objects = root / 'objects'; folder = objects / 'val_object'; folder.mkdir(parents=True)
        points = np.arange(24, dtype=np.float32).reshape(8, 3) / 24
        meta = {'object_id': 'val_object', 'category': 'Chair', 'seen': True, 'split': 'val',
                'prompt_version': 'v2', 'training_ready': True,
                'set_targets': [{'name': 'arm'}], 'instance_targets': [{'instance_id': 1}]}
        runner.write(folder / 'meta.json', meta)
        arrays = {'points.npy': points, 'feat_vis.npy': np.ones(8, np.uint8),
                  'dino_feat.npy': np.zeros((8, 384), np.float32),
                  'raw_prompt_text_logit.npy': np.linspace(0, 1, 8, dtype=np.float32)[None],
                  'gt_mask_set.npy': np.array([[0, 0, 1, 1, 1, 1, 0, 0]], np.uint8)}
        for name, value in arrays.items(): np.save(folder / name, value, allow_pickle=False)
        run = root / 'native'; source = run / 'val/identity'; source.mkdir(parents=True)
        cfg = ExperimentConfig(manifest=str(root / 'fixture_manifest.json'), objects=str(objects), output=str(run),
                               protocol='text', backbone='small', dino='pca64', points=8, steps=4000, seed=0)
        np.savez(run / 'pca.npz', mean=np.zeros(384), components=np.zeros((384, 64)))
        pca_sha = runner.sha(run / 'pca.npz'); manifest_sha = '1' * 64; train_ids = '2' * 64
        runner.write(run / 'pca.json', {'pca_sha256': pca_sha, 'train_ids_sha256': train_ids, 'feature_scale': 2.5})
        cp = run / 'checkpoint.pt'
        torch.save({'format_version': 1, 'config': cfg.to_dict(), 'model': build_model(cfg).state_dict(),
                    'steps_completed': 4000, 'manifest_sha256': manifest_sha, 'output_threshold': .3,
                    'pca_sha256': pca_sha, 'train_ids_sha256': train_ids, 'dino_feature_scale': 2.5}, cp)
        cp_sha = runner.sha(cp); scores = np.linspace(.01, .99, 8, dtype=np.float32)[None]
        np.save(source / 'val_object.npy', scores, allow_pickle=False)
        runner.write(source / 'config.json', {'split': 'val', 'transform': 'identity', 'protocol': 'text',
              'point_order': 'points.npy', 'evaluation_source': 'real', 'row_order': 'meta.json/set_targets',
              'checkpoint_sha256': cp_sha, 'output_threshold': .3,
              'objects': {'val_object': {'category': 'Chair', 'seen': True, 'targets': meta['set_targets'],
                         'sha256': runner.sha(source / 'val_object.npy')}}})
        runner.write(source / 'metrics.json', {'fixture_only': True})
        runner.write(run / 'audit.json', {'checkpoint_sha256': cp_sha, 'threshold_refitted': False,
            'pca_refitted': False, 'files_sha256': {'val_object/' + p.name: runner.sha(p) for p in folder.iterdir()}})
        rows = [{k: meta[k] for k in ('object_id', 'category', 'seen', 'split')}]
        expected = {'protocol': 'text', 'seed': 0, 'output_threshold': .3, 'pca_sha256': pca_sha}
        return source, objects, rows, cp, cp_sha, expected, manifest_sha, scores

    def test_val_bridge_keeps_true_val_identity_and_exact_probabilities(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source, objects, rows, cp, cp_sha, expected, manifest, scores = self.build_bridge(root)
            result = runner.import_val(source, objects, rows, root / 'imported', cp, cp_sha, expected, manifest)
            actual = np.load(root / 'imported/text/val_object.npy', allow_pickle=False)
            self.assertTrue(np.array_equal(actual, scores)); self.assertEqual(result['split'], 'val')
            self.assertFalse(result['test_evaluated'])
            self.assertEqual(runner.read(root / 'imported/text/val_object.json')['split'], 'val')
            self.assertEqual(runner.sha(source / 'val_object.npy'), runner.sha(root / 'imported/text/val_object.npy'))

    def test_val_bridge_rejects_pca_input_and_frozen_threshold_drift(self):
        for change in ('pca', 'input', 'threshold', 'audit'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); source, objects, rows, cp, cp_sha, expected, manifest, _ = self.build_bridge(root)
                if change == 'pca': (cp.parent / 'pca.npz').write_bytes(b'changed')
                if change == 'input': (objects / 'val_object/points.npy').write_bytes(b'changed')
                if change == 'threshold': expected['output_threshold'] = .4
                if change == 'audit':
                    audit = runner.read(cp.parent / 'audit.json'); audit['files_sha256'].pop('val_object/dino_feat.npy')
                    runner.write(cp.parent / 'audit.json', audit)
                with self.assertRaises(ValueError):
                    runner.import_val(source, objects, rows, root / 'imported', cp, cp_sha, expected, manifest)
                self.assertFalse((root / 'imported').exists())

    def test_completed_stage_resume_is_bound_to_artifacts_and_command(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp); artifact = output / 'done'; artifact.mkdir(); (artifact / 'result.txt').write_text('ok')
            value = {'argv': ['fixture'], 'complete': True, 'exit_code': 0,
                     'artifact_sha256': {str(artifact / 'result.txt'): runner.sha(artifact / 'result.txt')}}
            runner.write(output / 'stages/example.json', value)
            self.assertEqual(runner.command(['fixture'], 'example', output, artifact, deps=output, resume=True), value)
            with self.assertRaises(ValueError): runner.command(['other'], 'example', output, artifact, deps=output, resume=True)
            (artifact / 'result.txt').write_text('changed')
            with self.assertRaises(ValueError): runner.command(['fixture'], 'example', output, artifact, deps=output, resume=True)

    def test_val_statistics_reuse_core_without_relabeling_to_test(self):
        # Exercise both protocols, six actual seed slots, deterministic repeats,
        # all four operators/modes and five tau using tiny fabricated val data.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); objects = root / 'objects'; folder = objects / 'fixture_val'; folder.mkdir(parents=True)
            points = np.arange(24, dtype=np.float32).reshape(8, 3) / 24
            meta = {'object_id': 'fixture_val', 'category': 'Chair', 'seen': True, 'split': 'val',
                    'prompt_version': 'v2', 'training_ready': True,
                    'set_targets': [{'name': 'arm'}], 'instance_targets': [{'instance_id': 1}]}
            runner.write(folder / 'meta.json', meta)
            gt = np.array([[0, 0, 1, 1, 1, 1, 0, 0]], np.uint8); scores = gt.astype(np.float32) * .9 + .05
            for name, value in {'points.npy': points, 'feat_vis.npy': np.ones(8, np.uint8),
                'prompt_vis_click.npy': np.ones((1, 8), np.uint8), 'gt_mask_set.npy': gt, 'gt_mask_instance.npy': gt,
                'raw_prompt_text_logit.npy': scores, 'raw_prompt_click_logit.npy': scores}.items():
                np.save(folder / name, value, allow_pickle=False)
            for p in runner.PROTOCOLS:
                write_prediction(root / 'predictions' / p, folder, p, scores)
            executions = {}; imported = {}
            for p in runner.PROTOCOLS:
                for seed in runner.SEEDS:
                    destination = root / 'eval' / p / seed
                    evaluate(['--objects', str(objects), '--output', str(destination), '--protocol', p, '--edits',
                              '--bootstrap', '2', '--prediction', 'main=' + str(root / 'predictions'),
                              '--prediction', 'pointsam_mask=' + str(root / 'predictions')])
                    executions[(p, seed)] = destination
                    imported[(p, seed)] = root / 'imports' / p / seed
                    runner.write(imported[(p, seed)] / p / 'import_metadata.json', {'output_threshold': .5, 'checkpoint_sha256': 'a' * 64})
            e5 = runner.read(ROOT / 'configs/final_test/c_e5_candidate.json')
            # Receipt creation checks equality of deterministic observations;
            # fixture thresholds equal0.5, unlike the actual baseline snapshot.
            receipt = {'schema': 'fixture_val', 'tasks': [], 'protocols': {}}
            for p in runner.PROTOCOLS:
                methods = {'main': {'kind': 'learned', 'seeds': list(runner.SEEDS)}}
                methods.update({m: {'kind': 'deterministic', 'seeds': ['deterministic']} for m in runner.BASELINES})
                receipt['protocols'][p] = {'methods': methods, 'comparisons': [{'method': 'main', 'baseline': m} for m in runner.BASELINES]}
                for m, setting in methods.items():
                    for seed in setting['seeds']:
                        path = executions[(p, '0' if m != 'main' else seed)]
                        task = {'protocol': p, 'method': m, 'seed': seed, 'output_root': str(path), 'file_sha256': {}}
                        for file in ('config.json', f'{p}/records.json', f'{p}/edit_records.json', f'{p}/gt_edit_controls.json'):
                            task['file_sha256'][file] = runner.sha(path / file)
                        receipt['tasks'].append(task)
            actual = runner.aggregate_val(receipt, e5, root / 'summary', 2, 20261125)
            self.assertTrue(actual['validation_only']); self.assertFalse(actual['final_test_evaluated'])
            self.assertEqual(actual['task_count'], 12)
            for p in runner.PROTOCOLS:
                self.assertEqual(actual['tables'][p]['seen']['segmentation']['main']['n_seeds'], 3)
                self.assertEqual(actual['tables'][p]['seen']['segmentation']['raw']['n_seeds'], 1)
                self.assertIsNone(actual['tables'][p]['unseen'])
            curves = runner.read(root / 'summary/sensitivity/summary.json')
            self.assertEqual(len(curves['sensitivity']), 320)
            self.assertTrue(all(r['group'] == 'seen' for r in curves['sensitivity']))
            self.assertEqual(runner.read(executions[('text', '0')] / 'config.json')['split'], 'val')


if __name__ == '__main__': unittest.main()
