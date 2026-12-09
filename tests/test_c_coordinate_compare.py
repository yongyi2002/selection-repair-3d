"""Analytic, synthetic-only tests for the coordinate audit (no dataset/model I/O)."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from srepair.edit import c_coordinate_compare as audit


def bundle(*, aws=True, seed=0, rows=((2, 0), (2, 1), (2, 2)), drags=(0, 1), points=3):
    values = np.zeros((len(rows), len(drags), points, 3), dtype=np.float64)
    for row, (target, repair) in enumerate(rows):
        for column, drag in enumerate(drags):
            values[row, column, :, 0] = 100 * target + 10 * repair + drag
            values[row, column, :, 1] = np.arange(points)
    result = {'raw_positions': values.copy(), 'clamped_positions': values.copy(),
              'target_ids': np.array([t for t, _ in rows], dtype=np.int64),
              'repair_seeds': np.array([r for _, r in rows], dtype=np.int64)}
    if aws:
        result.update(editing_seed=np.int64(seed), drag_indices=np.array(drags, dtype=np.int64))
    return result


def validate(value, *, aws=True, seed=0):
    return audit.validate_bundle(value, aws=aws, editing_seed=seed,
                                 targets=(2,), points=3, drags=(0, 1))


def synthetic_receipt():
    plan = {'scope': 'seen-val-only', 'objects_root': '/canonical/objects',
            'objects': [{'object_id': 'x', 'valid_targets': [2], 'category': 'synthetic'}],
            'file_bindings': {'/canonical/objects/x/points.npy': 'correct-order-sha'},
            'repair_seeds': [0, 1, 2], 'drag_indices': list(range(16))}
    plan['plan_sha256'] = audit.canonical_digest(plan)
    intake = {'schema': 'srepair_c_coordinate_intake_v1', 'schema_version': 1,
              'complete': True, 'status': 'complete', 'scope': 'original-seen-val-only',
              'accepted_plan_id': plan['plan_sha256'], 'plan_file_sha256': 'plan-file-sha',
              'checks': {name: True for name in audit.REQUIRED_CHECKS},
              'objects': {'x': {'points': {'path': '/relocated/points.npy', 'sha256': 'correct-order-sha'}}},
              'checkpoints': [{'key': f'{network}_seed{seed}', 'network': network,
                               'editing_seed': seed, 'files': [{'object_id': 'x', 'target_ids': [2]}]}
                              for network in ('A', 'B') for seed in (0, 1, 2)]}
    return plan, intake


class CoordinateComparisonTest(unittest.TestCase):
    def test_real_export_constraints_wrapper_through_complete_synthetic_preflight(self):
        # Exercise the same wrapper/file-binding chain as export_coordinates.py,
        # with 55 made-up objects and 459 made-up targets. Coordinate files are
        # synthetic markers: preflight must never load their array contents.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            aws_root, c_root, points_root = root / 'aws', root / 'c', root / 'points'

            def bind_json(name, value):
                path = root / name
                path.write_text(json.dumps(value) + '\n')
                return {'path': str(path), 'sha256': audit.sha256(path)}

            objects, constraints, points, file_bindings = [], {}, {}, {}
            for i in range(55):
                oid = f'synthetic_{i:02d}'
                targets = list(range(9 if i < 19 else 8))
                path = points_root / oid / 'points.npy'
                path.parent.mkdir(parents=True)
                np.save(path, np.zeros((2048, 3), np.float32))
                digest = audit.sha256(path)
                file_bindings[str(path)] = digest
                points[oid] = {'points': {'path': str(path), 'sha256': digest}}
                objects.append({'object_id': oid, 'category': 'synthetic', 'valid_targets': targets})
                constraints[oid] = {'category': 'synthetic', 'points_npy_sha256': digest,
                                    'points': 2048, 'object_height': 1., 'valid_targets': targets,
                                    'targets': {str(t): {'control_indices': [0],
                                                        'drags': [[.1, 0., 0.]] * 16} for t in targets}}
            self.assertEqual(sum(len(o['valid_targets']) for o in objects), 459)
            plan = {'scope': 'seen-val-only', 'objects_root': str(points_root), 'objects': objects,
                    'file_bindings': file_bindings, 'repair_seeds': [0, 1, 2], 'drag_indices': list(range(16))}
            plan['plan_sha256'] = audit.canonical_digest(plan)
            plan_binding = bind_json('plan.json', plan)
            checkpoints, selected, index = [], [], {}
            c_results = {network: {'complete': True, 'coordinate_output_files_sha256': {}} for network in 'AB'}
            for network in 'AB':
                for seed in range(3):
                    key = f'{network}_seed{seed}'
                    cp_sha = f'{1 + seed + (3 if network == "B" else 0):064x}'
                    selected.append({'network': network, 'editing_seed': seed, 'sha256': cp_sha})
                    files = []
                    for obj in objects:
                        oid = obj['object_id']
                        relative = f'coordinates/{key}/{oid}.npz'
                        c_relative = f'replay_{network}/{relative}'
                        aws_path, c_path = aws_root / relative, c_root / c_relative
                        aws_path.parent.mkdir(parents=True, exist_ok=True)
                        c_path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez(aws_path, synthetic_marker=np.int64(1))
                        c_path.write_bytes(aws_path.read_bytes())
                        digest = audit.sha256(aws_path)
                        index[relative] = digest
                        c_results[network]['coordinate_output_files_sha256'][relative] = digest
                        files.append({'object_id': oid, 'aws_relative_path': relative,
                                      'aws_sha256': digest, 'c_relative_path': c_relative,
                                      'c_sha256': digest, 'target_ids': obj['valid_targets']})
                    checkpoints.append({'key': key, 'network': network, 'editing_seed': seed,
                                        'checkpoint_sha256': cp_sha, 'files': files})
            intake = {'schema': 'srepair_c_coordinate_intake_v1', 'schema_version': 1,
                      'complete': True, 'status': 'complete', 'scope': 'original-seen-val-only',
                      'accepted_plan_id': plan['plan_sha256'], 'plan_file_sha256': plan_binding['sha256'],
                      'checks': {name: True for name in audit.REQUIRED_CHECKS},
                      'objects': points, 'checkpoints': checkpoints,
                      'bindings': {
                          'constraints': bind_json('constraints.json', {'label': audit.EXPORT_LABEL, 'objects': constraints}),
                          'selected_checkpoints': bind_json('selected.json', {'selected_checkpoints': selected}),
                          'export_receipt': bind_json('export_receipt.json', {'synthetic': True}),
                          'aws_files_sha256': bind_json('FILES_SHA256.json', index),
                          'c_results': {network: bind_json(f'{network}_RESULT.json', c_results[network])
                                        for network in 'AB'}}}
            with patch.object(audit, 'ACCEPTED_PLAN_ID', plan['plan_sha256']):
                returned_objects, returned_constraints = audit.preflight(intake, plan, plan_binding['sha256'],
                                                                          aws_root, c_root)
            self.assertEqual(set(returned_objects), set(constraints))
            self.assertEqual(returned_constraints, constraints)
            # The wrapper is mandatory: a flat old-style mapping and a misleading
            # provenance label are rejected, rather than silently accepted.
            with self.assertRaisesRegex(ValueError, 'constraints wrapper'):
                audit.parse_constraints(constraints)
            with self.assertRaisesRegex(ValueError, 'provenance label'):
                audit.parse_constraints({'label': 'training-time originals', 'objects': constraints})

    def test_rms_pools_squared_vector_lengths_with_point_counts(self):
        # One error-free point and three points displaced by 2: RMS is sqrt(3),
        # not mean(case RMS)=1, nor a coordinate-wise RMS=sqrt(3/3)=1.
        accumulator = audit.Accumulator()
        first = audit.compare_case(np.zeros((1, 3)), np.zeros((1, 3)),
                                   drag_length=1., object_height=2.)
        error = np.zeros((3, 3))
        error[:, 0] = 2.
        second = audit.compare_case(error, np.zeros_like(error), drag_length=1., object_height=2.)
        accumulator.add(first, {'case': 0})
        accumulator.add(second, {'case': 1})
        pooled = accumulator.finish()
        self.assertEqual(pooled['point_count'], 4)
        self.assertAlmostEqual(pooled['absolute']['rms_l2'], np.sqrt(3.))
        self.assertAlmostEqual(pooled['height_normalized']['rms_l2'], np.sqrt(3.) / 2.)
        self.assertEqual(pooled['worst_point']['case'], 1)

    def test_normalization_is_per_drag_before_pooling(self):
        accumulator = audit.Accumulator()
        for length in (1., 2.):
            displaced = np.array([[length, 0., 0.]])
            case = audit.compare_case(displaced, np.zeros_like(displaced),
                                      drag_length=length, object_height=10.)
            accumulator.add(case, {'length': length})
        result = accumulator.finish()
        self.assertEqual(result['drag_normalized']['rms_l2'], 1.)
        self.assertAlmostEqual(result['absolute']['rms_l2'], np.sqrt(2.5))

    def test_different_archive_headers_do_not_imply_coordinate_differences(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / 'first.npz', Path(temporary) / 'second.npz'
            content = bundle(aws=False)
            # Different ZIP entry order changes file SHA without changing values.
            np.savez(first, **content)
            np.savez(second, **dict(reversed(list(content.items()))))
            self.assertNotEqual(audit.sha256(first), audit.sha256(second))
            a, ai = audit.load_bundle(first, aws=False, editing_seed=0, targets=(2,), points=3, drags=(0, 1))
            c, ci = audit.load_bundle(second, aws=False, editing_seed=0, targets=(2,), points=3, drags=(0, 1))
            self.assertEqual(ai, ci)
            result = audit.compare_case(a['raw_positions'][0, 0], c['raw_positions'][0, 0],
                                        drag_length=1., object_height=1.)
            self.assertTrue(result['bitwise_equal'])

    def test_case_and_drag_order_can_differ_but_points_are_never_permuted(self):
        aws = bundle(rows=((2, 2), (2, 0), (2, 1)), drags=(1, 0))
        c = bundle(aws=False)
        ai, ci = validate(aws), validate(c, aws=False)
        self.assertNotEqual(ai['row_keys'], ci['row_keys'])
        self.assertNotEqual(ai['drag_keys'], ci['drag_keys'])
        for key in ci['rows']:
            for drag in (0, 1):
                result = audit.compare_case(aws['raw_positions'][ai['rows'][key], ai['drags'][drag]],
                                            c['raw_positions'][ci['rows'][key], ci['drags'][drag]],
                                            drag_length=1., object_height=1.)
                self.assertTrue(result['bitwise_equal'])
        # A point permutation is a difference, not an invitation to nearest-neighbour match.
        result = audit.compare_case(aws['raw_positions'][0, 0, ::-1],
                                    c['raw_positions'][ci['rows'][(2, 2)], ci['drags'][1]],
                                    drag_length=1., object_height=1.)
        self.assertFalse(result['within_tolerance'])
        self.assertEqual(result['absolute']['max_l2'], 2.)

    def test_external_point_order_hash_is_a_hard_pre_array_gate(self):
        plan, intake = synthetic_receipt()
        with patch.object(audit, 'ACCEPTED_PLAN_ID', plan['plan_sha256']):
            audit.validate_intake(intake, plan, 'plan-file-sha', expected_objects=1, expected_targets=1)
            intake['objects']['x']['points']['sha256'] = 'same-points-different-order-sha'
            with self.assertRaisesRegex(ValueError, 'point-order hash mismatch'):
                audit.validate_intake(intake, plan, 'plan-file-sha', expected_objects=1, expected_targets=1)

    def test_external_receipt_cannot_omit_point_order_check(self):
        plan, intake = synthetic_receipt()
        intake['checks']['point_order_verified'] = False
        with patch.object(audit, 'ACCEPTED_PLAN_ID', plan['plan_sha256']):
            with self.assertRaisesRegex(ValueError, 'point_order_verified'):
                audit.validate_intake(intake, plan, 'plan-file-sha', expected_objects=1, expected_targets=1)

    def test_receipt_file_hash_and_failed_state_are_not_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            receipt = directory / 'intake.json'
            receipt.write_text('{}\n')
            args = argparse.Namespace(output=directory / 'new-output', intake=receipt,
                                      intake_sha256='not-the-file-sha', plan=directory / 'never-opened.json',
                                      aws_root=directory, c_replay_root=directory)
            with self.assertRaisesRegex(ValueError, 'External intake SHA-256'):
                audit.run(args)
            self.assertTrue((args.output / 'REGISTRATION.json').is_file())
            failure = json.loads((args.output / 'FAILURE.json').read_text())
            self.assertFalse(failure['complete'])
            self.assertEqual(failure['processed_file_pairs'], [])
            self.assertFalse((args.output / 'SUMMARY.json').exists())
            with self.assertRaises(FileExistsError):
                audit.run(args)

    def test_duplicate_missing_and_wrong_seed_metadata_are_rejected(self):
        duplicate = bundle()
        duplicate['repair_seeds'][1] = 0
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate(duplicate)
        missing = bundle()
        missing['target_ids'][0] = 99
        with self.assertRaisesRegex(ValueError, 'Missing or unexpected'):
            validate(missing)
        with self.assertRaisesRegex(ValueError, 'Wrong editing_seed'):
            validate(bundle(seed=2))
        missing_drag = bundle()
        missing_drag['drag_indices'][:] = 0
        with self.assertRaisesRegex(ValueError, 'duplicate drag'):
            validate(missing_drag)

    def test_nan_float32_wrong_shape_and_unexpected_keys_are_rejected(self):
        for kind, message in (('nan', 'nonfinite'), ('dtype', 'float64'),
                              ('shape', 'wrong shape'), ('key', 'archive keys')):
            with self.subTest(kind=kind):
                value = bundle()
                if kind == 'nan':
                    value['clamped_positions'][0, 0, 0, 0] = np.nan
                elif kind == 'dtype':
                    value['raw_positions'] = value['raw_positions'].astype(np.float32)
                elif kind == 'shape':
                    value['raw_positions'] = value['raw_positions'][:, :, :-1]
                else:
                    value['unexpected'] = np.int64(0)
                with self.assertRaisesRegex(ValueError, message):
                    validate(value)

    def test_scalar_and_integer_metadata_are_strict(self):
        value = bundle()
        value['editing_seed'] = np.array([0], np.int64)
        with self.assertRaisesRegex(ValueError, 'scalar'):
            validate(value)
        value = bundle()
        value['target_ids'] = value['target_ids'].astype(float)
        with self.assertRaisesRegex(ValueError, 'integer metadata'):
            validate(value)

    def test_tolerance_boundary_is_inclusive_and_above_boundary_is_retained(self):
        tolerance = audit.NORMALIZED_L2_TOLERANCE
        for value, accepted in ((tolerance, True), (np.nextafter(tolerance, np.inf), False)):
            result = audit.compare_case(np.array([[value, 0., 0.]]), np.zeros((1, 3)),
                                        drag_length=1., object_height=1.)
            self.assertEqual(result['within_tolerance'], accepted)
            accumulator = audit.Accumulator()
            accumulator.add(result, {'case': 'boundary'})
            self.assertEqual(accumulator.finish()['within_tolerance'], accepted)
        # A constant boundary array must not fail from RMS sum roundoff.
        constant = np.zeros((2048, 3))
        constant[:, 0] = tolerance
        result = audit.compare_case(constant, np.zeros_like(constant), drag_length=1., object_height=1.)
        self.assertTrue(result['within_tolerance'])

    def test_signed_zero_numeric_equality_is_not_bitwise_equality(self):
        a, c = np.zeros((2, 3)), np.zeros((2, 3))
        a[0, 0] = -0.
        result = audit.compare_case(a, c, drag_length=1., object_height=1.)
        self.assertTrue(result['numeric_equal'])
        self.assertFalse(result['bitwise_equal'])
        self.assertEqual(result['absolute']['max_l2'], 0.)

    def test_maximum_is_vector_l2_not_max_component(self):
        a = np.array([[3., 4., 0.], [0., 0., 1.]])
        result = audit.compare_case(a, np.zeros_like(a), drag_length=5., object_height=10.)
        self.assertEqual(result['absolute']['max_l2'], 5.)
        self.assertEqual(result['absolute']['max_component_abs'], 4.)
        self.assertEqual(result['worst_point']['point_index'], 0)
        self.assertEqual(result['drag_normalized']['max_l2'], 1.)

    def test_clamped_controls_use_canonical_rest_points_and_exact_drag(self):
        rest = np.arange(12, dtype=float).reshape(4, 3)
        controls = np.array([1, 3])
        drag = np.array([.5, 0., -.5])
        positions = rest.copy()
        positions[controls] += drag
        exact = audit.controls_check(positions, rest, controls, drag)
        self.assertTrue(exact['numeric_equal'])
        positions[3, 0] += 1e-6
        mismatch = audit.controls_check(positions, rest, controls, drag)
        self.assertFalse(mismatch['numeric_equal'])
        self.assertAlmostEqual(mismatch['max_l2'], 1e-6)

    def test_nonfinite_differences_or_invalid_normalizer_do_not_become_a_pass(self):
        a = np.zeros((1, 3))
        for length in (0., float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'drag length'):
                audit.compare_case(a, a, drag_length=length, object_height=1.)
        with self.assertRaises((FloatingPointError, ValueError)):
            audit.compare_case(np.full((1, 3), np.finfo(float).max),
                               np.full((1, 3), -np.finfo(float).max),
                               drag_length=1., object_height=1.)


if __name__ == '__main__':
    unittest.main()
