"""Synthetic-only admission/aggregation tests; no project object or model loads."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from srepair.edit import c_select_lambda as selector


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class SyntheticBundle:
    def __init__(self, root):
        self.root = root
        self.objects = root / 'objects'
        self.reference = root / 'reference'
        self.ids = ['1' * 32, '2' * 32]
        rows = [{'object_id': oid, 'category': category, 'split': 'val', 'seen': True}
                for oid, category in zip(self.ids, ('Chair', 'Lamp'))]
        rows += [{'object_id': '3' * 32, 'category': 'Chair', 'split': 'train', 'seen': True},
                 {'object_id': '4' * 32, 'category': 'Bed', 'split': 'test', 'seen': False}]
        self.manifest = root / 'manifest.json'
        write_json(self.manifest, {'objects': rows})
        decisions = self.reference / 'confirmed_decisions.md'
        decisions.parent.mkdir(parents=True)
        decisions.write_text('Synthetic-only confirmed protocol snapshot')
        decisions_sha = selector.sha(decisions)
        self.policy = selector.SelectionPolicy(manifest_sha256=selector.sha(self.manifest),
                                               object_count=2, point_count=4,
                                               confirmed_decisions_sha256=decisions_sha,
                                               pca_sha256=hashlib.sha256(b'synthetic PCA').hexdigest())
        inputs, output_hashes, metas = {}, {}, {}
        for row in rows[:2]:
            oid = row['object_id']
            folder = self.objects / oid
            folder.mkdir(parents=True)
            meta = {**row, 'instance_targets': [{'instance_id': 0, 'name': 'part'}]}
            metas[oid] = meta
            write_json(folder / 'meta.json', meta)
            np.save(folder / 'points.npy', np.arange(12, dtype=np.float32).reshape(4, 3))
            np.save(folder / 'gt_mask_instance.npy', np.array([[1, 1, 0, 0]], dtype=bool))
            write_json(folder / 'clicks.json', {'synthetic': True})
            inputs[oid] = {name: selector.sha(folder / name)
                           for name in ('meta.json', 'points.npy', 'gt_mask_instance.npy', 'clicks.json')}
            reference_object = self.reference / 'objects' / oid
            reference_object.mkdir(parents=True)
            audit = {'object_id': oid, 'split': 'val', 'inputs': inputs[oid],
                     'targets': [{'target_index': 0, 'instance_id': 0, 'valid': True,
                                  'reasons': [], 'distinct_controls': [0]}]}
            write_json(reference_object / 'audit.json', audit)
            np.savez_compressed(reference_object / 'target_0000.npz', positions=np.zeros((16, 4, 3)),
                                drags=np.zeros((16, 3)), control_indices=np.array([0]))
            for p in reference_object.iterdir():
                output_hashes[str(p.relative_to(self.reference))] = selector.sha(p)
        write_json(self.reference / 'FILES_SHA256.json', output_hashes)
        registration = {'manifest_sha256': self.policy.manifest_sha256, 'inputs': inputs,
                        'source': {'frozen_solver.py': selector.SOLVER_SHA},
                        'fractions': [.05, .15], 'directions': selector.REGISTERED_DIRECTIONS}
        write_json(self.reference / 'registration.json', registration)
        write_json(self.reference / 'approval.json', {'confirmed_commit': selector.CONFIRMED_COMMIT,
                                                      'confirmed_decisions_sha256': decisions_sha})
        self.acceptance = root / 'C_ACCEPTANCE.json'
        write_json(self.acceptance, {'schema': 'srepair_c_seen_val_reference_acceptance_v1',
                                     'complete': True, 'scope': 'seen-val', 'object_ids': self.ids,
                                     'confirmed_commit': selector.CONFIRMED_COMMIT,
                                     'registration_sha256': selector.sha(self.reference / 'registration.json'),
                                     'files_sha256': selector.sha(self.reference / 'FILES_SHA256.json')})
        self.runs, self.checkpoint_sha, registry = {}, {}, []
        for seed in (0, 1, 2):
            folder = root / 'runs' / str(seed)
            predictions = folder / 'val/identity'
            predictions.mkdir(parents=True)
            (folder / 'checkpoint.pt').write_bytes(f'Synthetic checkpoint {seed}'.encode())
            (folder / 'pca.npz').write_bytes(b'synthetic PCA')
            self.checkpoint_sha[seed] = selector.sha(folder / 'checkpoint.pt')
            fixed = {'protocol': 'click', 'source': 'real', 'representation': 'raw', 'dino': 'pca64',
                     'backbone': 'pointnet2', 'head': 'direct', 'seed': seed, 'steps': 8000}
            write_json(folder / 'config.json', fixed)
            write_json(folder / 'pca.json', {'synthetic': True})
            write_json(folder / 'results.json', {'output_threshold': selector.THRESHOLDS[seed]})
            audit = {'manifest_sha256': self.policy.manifest_sha256, 'val_ids': self.ids,
                     'test_arrays_read': False,
                     'pca': {'pca_sha256': self.policy.pca_sha256, 'feature_scale': selector.FEATURE_SCALE},
                     'val_files_sha256': {oid + '/' + name: digest
                                          for oid, values in inputs.items() for name, digest in values.items()}}
            write_json(folder / 'audit.json', audit)
            cfg = {'split': 'val', 'protocol': 'click', 'transform': 'identity', 'dtype': 'float32',
                   'checkpoint_sha256': self.checkpoint_sha[seed], 'output_threshold': selector.THRESHOLDS[seed],
                   'row_order': 'meta.json/instance_targets', 'point_order': 'points.npy', 'config': fixed,
                   'objects': {}}
            for row in rows[:2]:
                oid = row['object_id']
                np.save(predictions / (oid + '.npy'), np.full((1, 4), .5, dtype=np.float32))
                cfg['objects'][oid] = {'category': row['category'], 'seen': True, 'shape': [1, 4],
                                       'targets': metas[oid]['instance_targets'],
                                       'sha256': selector.sha(predictions / (oid + '.npy'))}
            write_json(predictions / 'config.json', cfg)
            registry.append({'arm': 'B02', 'seed': seed, 'protocol': 'click',
                             'checkpoint_sha256': self.checkpoint_sha[seed],
                             'pca_sha256': self.policy.pca_sha256, 'dino_feature_scale': selector.FEATURE_SCALE,
                             'output_threshold': selector.THRESHOLDS[seed], 'updates_trained': 8000})
            self.runs[str(seed)] = str(folder)
        self.registry = root / 'registry.json'
        write_json(self.registry, registry)

    def plan(self):
        with patch.object(selector, 'CHECKPOINT_SHA', self.checkpoint_sha):
            return selector.build_plan(manifest_path=self.manifest, objects_root=self.objects,
                                       reference_root=self.reference, reference_acceptance=self.acceptance,
                                       run_paths=self.runs, registry_path=self.registry, policy=self.policy)


class SelectionTests(unittest.TestCase):
    def test_all_grid_cells_required(self):
        with self.assertRaisesRegex(ValueError, 'nine'):
            selector.select_pair({(1, 1): 0.1})

    def test_tie_rule_is_global_inclusive_lexicographic(self):
        scores = {pair: 1.0 for pair in selector.GRID}
        scores[(100, 100)] = 0.0
        scores[(1, 10)] = .0001
        scores[(1, 1)] = .00010001
        result = selector.select_pair(scores)
        self.assertEqual((result['lambda_h'], result['lambda_a']), (1, 10))
        self.assertEqual(result['minimum_grid_score'], 0)

    def test_nonfinite_grid_never_freezes(self):
        scores = {pair: 1.0 for pair in selector.GRID}
        scores[(1, 1)] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            selector.select_pair(scores)

    def test_scope_rejects_unseen_val_and_inexact_population(self):
        row = {'object_id': '1' * 32, 'split': 'val', 'seen': False, 'category': 'Bed'}
        with self.assertRaisesRegex(ValueError, 'seen-val'):
            selector.selection_rows([row], expected_count=1)
        with self.assertRaisesRegex(ValueError, 'exact'):
            selector.selection_rows([{**row, 'split': 'test'}], expected_count=1)

    def test_aggregation_weights_objects_and_categories_not_target_rows(self):
        targets = {'a': [0, 1], 'b': [0], 'c': [0]}
        categories = {'a': 'Chair', 'b': 'Chair', 'c': 'Lamp'}
        records = []
        for oid, ts in targets.items():
            for seed in (0, 1):
                for target in ts:
                    for drag in (0, 1):
                        v = (1 + 2 * target + 2 * drag + 2 * seed) if oid == 'a' else (10 if oid == 'b' else 20)
                        records.append({'object_id': oid, 'category': categories[oid], 'target_id': target,
                                        'repair_seed': seed, 'drag_index': drag, 'balanced_error': v})
        result = selector.aggregate_primary(records, expected_targets=targets, expected_categories=categories,
                                            expected_repair_seeds=(0, 1), expected_drags=(0, 1))
        self.assertEqual(result['objects']['a'], 4)
        self.assertEqual(result['categories'], {'Chair': 7, 'Lamp': 20})
        self.assertEqual(result['mean'], 13.5)
        with self.assertRaisesRegex(ValueError, 'coverage'):
            selector.aggregate_primary(records[:-1], expected_targets=targets, expected_categories=categories,
                                       expected_repair_seeds=(0, 1), expected_drags=(0, 1))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            selector.aggregate_primary(records + records[:1], expected_targets=targets,
                                       expected_categories=categories, expected_repair_seeds=(0, 1),
                                       expected_drags=(0, 1))

    def test_prepare_is_hash_only_and_does_not_open_arrays(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = SyntheticBundle(Path(d))
            with patch('numpy.load', side_effect=AssertionError('prepare must not open arrays')):
                plan = fixture.plan()
            self.assertEqual(len(plan['objects']), 2)
            self.assertFalse(plan['new_model_inference'])
            self.assertEqual(len(plan['grid']), 9)
            # Custom policy is a test-only prepare seam, never admitted by production run.
            with self.assertRaisesRegex(ValueError, '55-object'):
                selector.validate_plan(plan)

    def test_reference_acceptance_cannot_be_missing_or_train_scope(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = SyntheticBundle(Path(d))
            a = json.loads(fixture.acceptance.read_text())
            a['scope'] = 'train'
            write_json(fixture.acceptance, a)
            with self.assertRaisesRegex(ValueError, 'exact seen-val'):
                fixture.plan()

    def test_changed_probability_bytes_are_rejected_before_arrays(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = SyntheticBundle(Path(d))
            p = Path(fixture.runs['0']) / 'val/identity' / (fixture.ids[0] + '.npy')
            p.write_bytes(p.read_bytes() + b'corruption')
            with self.assertRaisesRegex(ValueError, 'hash changed'):
                fixture.plan()

    def test_unknown_reference_target_or_outside_scope_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = SyntheticBundle(Path(d))
            mf = fixture.reference / 'FILES_SHA256.json'
            m = json.loads(mf.read_text())
            m['objects/' + '4' * 32 + '/target_0000.npz'] = '0' * 64
            write_json(mf, m)
            a = json.loads(fixture.acceptance.read_text()); a['files_sha256'] = selector.sha(mf)
            write_json(fixture.acceptance, a)
            with self.assertRaisesRegex(ValueError, 'outside approved'):
                fixture.plan()

    def test_changed_direction_order_is_rejected_before_arrays(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = SyntheticBundle(Path(d))
            registration_path = fixture.reference / 'registration.json'
            registration = json.loads(registration_path.read_text())
            registration['directions'].reverse()
            write_json(registration_path, registration)
            a = json.loads(fixture.acceptance.read_text())
            a['registration_sha256'] = selector.sha(registration_path)
            write_json(fixture.acceptance, a)
            with self.assertRaisesRegex(ValueError, 'drag definition'):
                fixture.plan()

    def test_resume_does_not_ignore_unregistered_grid_rows(self):
        with tempfile.TemporaryDirectory() as d:
            obj = {'object_id': 'a', 'category': 'Chair', 'valid_targets': [0]}
            rows = [{'lambda_h': h, 'lambda_a': a} for h, a in selector.GRID for _ in range(48)]
            rows[-1] = {'lambda_h': 2, 'lambda_a': 2}
            p = Path(d) / 'object.json'
            write_json(p, {'complete': True, 'plan_sha256': 'plan', **obj, 'rows': rows})
            with self.assertRaisesRegex(ValueError, 'unregistered'):
                selector._completed_object({'plan_sha256': 'plan'}, obj, p)

    def test_atomic_result_does_not_replace_existing_temporary_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'result.json'
            p.with_name('result.json.tmp').write_text('partial')
            with self.assertRaises(FileExistsError):
                selector.atomic_json(p, {'ok': True})
            self.assertFalse(p.exists())

    def test_saved_object_means_are_not_flattened_across_categories(self):
        objects = [{'object_id': 'a', 'category': 'Chair', 'object_primary': {f'{h},{a}': .2 for h, a in selector.GRID}},
                   {'object_id': 'b', 'category': 'Chair', 'object_primary': {f'{h},{a}': .4 for h, a in selector.GRID}},
                   {'object_id': 'c', 'category': 'Lamp', 'object_primary': {f'{h},{a}': .9 for h, a in selector.GRID}}]
        result = selector.summarize_grid(objects)
        self.assertAlmostEqual(result['grid'][0]['balanced_error'], .6)
        self.assertEqual((result['selected']['lambda_h'], result['selected']['lambda_a']), (1, 1))


if __name__ == '__main__':
    unittest.main()
