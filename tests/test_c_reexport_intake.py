"""Synthetic intake contract tests; no model, solver, or real object is opened."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from srepair.edit.c_reexport_intake import (
    IntakeError, METRICS, audit_payload, check_constraints, check_declared_stats,
    compare_metric_rows, load, metric_rows, safe_relative, sha,
)


def objects():
    return {'synthetic-val': {'category': 'Chair', 'valid_targets': [2]}}


def rows():
    return [{'object_id': 'synthetic-val', 'category': 'Chair', 'target_id': 2,
             'repair_seed': r, 'editing_seed': 1, 'drag_index': d,
             'metrics': {name: 0.25 for name in METRICS}}
            for r in (0, 1, 2) for d in range(16)]


class ManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for f in ('export_receipt.json', 'constraints.json', 'metric_comparison.json'):
            (self.root / f).write_text('{}')
        self.index = {f.name: sha(f) for f in self.root.iterdir()}
        self.reindex()

    def reindex(self):
        (self.root / 'FILES_SHA256.json').write_text(json.dumps(self.index))

    def test_registered_bytes_pass(self):
        self.assertEqual(audit_payload(self.root), self.index)

    def test_corrupt_payload_rejected(self):
        (self.root / 'constraints.json').write_text('{"changed": true}')
        with self.assertRaisesRegex(IntakeError, 'SHA-256 mismatch'):
            audit_payload(self.root)

    def test_unregistered_payload_rejected(self):
        (self.root / 'new-heldout.json').write_text('{}')
        with self.assertRaisesRegex(IntakeError, 'Unregistered/missing'):
            audit_payload(self.root)

    def test_missing_payload_rejected(self):
        (self.root / 'constraints.json').unlink()
        with self.assertRaisesRegex(IntakeError, 'Unregistered/missing'):
            audit_payload(self.root)

    def test_manifest_cannot_register_unknown_data(self):
        self.index['heldout60/points.npy'] = '0' * 64
        self.reindex()
        with self.assertRaisesRegex(IntakeError, 'Unexpected registered'):
            audit_payload(self.root)

    def test_traversal_absolute_backslash_and_noncanonical_rejected(self):
        for name in ('../x', '/x', 'x/../y', './x', 'x//y', 'x\\y', ''):
            with self.subTest(name=name), self.assertRaises(IntakeError):
                safe_relative(name)

    def test_duplicate_manifest_key_rejected(self):
        (self.root / 'FILES_SHA256.json').write_text('{"x":"a", "x":"b"}')
        with self.assertRaisesRegex(IntakeError, 'Duplicate JSON'):
            audit_payload(self.root)

    def test_symlink_rejected(self):
        (self.root / 'link').symlink_to(self.root / 'constraints.json')
        with self.assertRaisesRegex(IntakeError, 'Symlink'):
            audit_payload(self.root)

    def test_nonfinite_json_rejected(self):
        (self.root / 'nan.json').write_text('{"value":NaN}')
        with self.assertRaisesRegex(IntakeError, 'Nonfinite'):
            load(self.root / 'nan.json')


class MetricAuditTest(unittest.TestCase):
    def test_exact_and_reordered_cases_use_identity_keys(self):
        r = rows()
        stats = compare_metric_rows(list(reversed(r)), r, objects(), 1)
        self.assertEqual(set(stats), METRICS)
        self.assertTrue(all(x['bitwise_identical'] and x['count'] == 48 for x in stats.values()))
        check_declared_stats(stats, stats)

    def test_difference_retained_without_changing_reference(self):
        old = rows(); new = copy.deepcopy(old)
        new[0]['metrics']['balanced_error'] += 0.125
        stats = compare_metric_rows(new, old, objects(), 1)
        s = stats['balanced_error']
        self.assertEqual(s['max_abs_difference'], 0.125)
        self.assertAlmostEqual(s['rms_difference'], 0.125 / (48 ** 0.5))
        self.assertEqual(s['not_bitwise'], 1)
        self.assertFalse(s['bitwise_identical'])
        self.assertEqual(old[0]['metrics']['balanced_error'], 0.25)

    def test_duplicate_case_rejected_even_if_count_is_correct(self):
        r = rows(); r[-1] = copy.deepcopy(r[0])
        with self.assertRaisesRegex(IntakeError, 'duplicated'):
            metric_rows(r, objects(), 1)

    def test_missing_case_rejected(self):
        with self.assertRaisesRegex(IntakeError, 'row count'):
            metric_rows(rows()[:-1], objects(), 1)

    def test_unknown_object_and_wrong_seed_category_rejected(self):
        for field, value in [('object_id', 'new-heldout'), ('editing_seed', 2), ('category', 'Guitar')]:
            r = rows(); r[0][field] = value
            with self.subTest(field=field), self.assertRaises(IntakeError):
                metric_rows(r, objects(), 1)

    def test_boolean_identity_and_nonfinite_metric_rejected(self):
        r = rows(); r[0]['repair_seed'] = False
        with self.assertRaisesRegex(IntakeError, 'Noninteger'):
            metric_rows(r, objects(), 1)
        for bad in (float('inf'), float('nan'), True):
            r = rows(); r[0]['metrics']['balanced_error'] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(IntakeError, 'Invalid metric'):
                metric_rows(r, objects(), 1)

    def test_metric_names_and_declared_statistics_checked(self):
        r = rows(); del r[0]['metrics']['balanced_error']
        with self.assertRaisesRegex(IntakeError, 'Metric names'):
            metric_rows(r, objects(), 1)
        s = compare_metric_rows(rows(), rows(), objects(), 1)
        bad = copy.deepcopy(s); bad['balanced_error']['not_bitwise'] = 1
        with self.assertRaisesRegex(IntakeError, 'Declared'):
            check_declared_stats(bad, s)

    def test_numeric_equality_is_not_ieee_byte_equality(self):
        old = rows(); new = copy.deepcopy(old)
        old[0]['metrics']['balanced_error'] = -0.0
        new[0]['metrics']['balanced_error'] = 0.0
        self.assertTrue(compare_metric_rows(new, old, objects(), 1)['balanced_error']['bitwise_identical'])


class ConstraintAuditTest(unittest.TestCase):
    def fixture(self):
        return {'synthetic-val': {'category': 'Chair', 'points_npy_sha256': '1' * 64,
                'points': 2048, 'object_height': 2., 'valid_targets': [2],
                'targets': {'2': {'control_indices': [10, 11], 'drags': [[1., 0., 0.]] * 16}}}}

    def test_exact_constraint_pass_and_point_identity_mismatch(self):
        expected = self.fixture(); check_constraints(copy.deepcopy(expected), expected)
        got = self.fixture(); got['synthetic-val']['points_npy_sha256'] = '0' * 64
        with self.assertRaisesRegex(IntakeError, 'points_npy'):
            check_constraints(got, expected)

    def test_wrong_population_control_order_and_drag_rejected(self):
        expected = self.fixture()
        bad = self.fixture(); bad['other'] = bad.pop('synthetic-val')
        with self.assertRaisesRegex(IntakeError, 'object IDs'):
            check_constraints(bad, expected)
        bad = self.fixture(); bad['synthetic-val']['targets']['2']['control_indices'] = [11, 10]
        with self.assertRaisesRegex(IntakeError, 'Control order'):
            check_constraints(bad, expected)
        bad = self.fixture(); bad['synthetic-val']['targets']['2']['drags'][0] = [0., 1., 0.]
        with self.assertRaisesRegex(IntakeError, 'Drag vectors'):
            check_constraints(bad, expected)


if __name__ == '__main__':
    unittest.main()
