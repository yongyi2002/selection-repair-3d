"""Analytic checks for complete-condition averaging and paired object resampling."""
import copy
import unittest

import numpy as np

from srepair.edit.c_editor_statistics import METRICS, aggregate_rows, paired_bootstrap


def metric(value):
    return {'balanced_error': value, 'target_error': value, 'background_error': value,
            'completion': 1., 'completion_deviation': 0.,
            'far_background_displacement': value / 2., 'local_distortion': value / 10.}


def records(oid, category, targets, *, edits=(0, 1, 2), repairs=(0, 1, 2), drags=(0, 1), fn=None):
    rows = []
    for e in edits:
        for r in repairs:
            for t in targets:
                for d in drags:
                    row = {'object_id': oid, 'category': category, 'target_id': t,
                           'repair_seed': r, 'drag_index': d,
                           'metrics': metric(fn(e, r, t, d) if fn else 1.)}
                    if e is not None:
                        row['editing_seed'] = e
                    rows.append(row)
    return rows


class EditorStatisticsTest(unittest.TestCase):
    def test_all_condition_axes_are_averaged_before_objects(self):
        population = {'x': {'category': 'C', 'targets': [0, 1]}}
        rows = records('x', 'C', [0, 1], fn=lambda e, r, t, d: 100 * e + 10 * r + 10 * t + 2 * d)
        ids, values, counts = aggregate_rows(rows, population, editing_seeds=(0, 1, 2), drag_indices=(0, 1))
        self.assertEqual(ids, ['x'])
        self.assertEqual(values[0, 0], 116.)
        self.assertEqual(counts['rows'], 3 * 3 * 2 * 2)
        _, reverse, _ = aggregate_rows(list(reversed(rows)), population,
                                       editing_seeds=(0, 1, 2), drag_indices=(0, 1))
        np.testing.assert_array_equal(values, reverse)

    def test_missing_entire_target_is_not_silently_reweighted(self):
        population = {'x': {'category': 'C', 'targets': [0, 1]}}
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            aggregate_rows(records('x', 'C', [0]), population,
                           editing_seeds=(0, 1, 2), drag_indices=(0, 1))

    def test_duplicate_and_unexpected_editing_replica_are_rejected(self):
        population = {'x': {'category': 'C', 'targets': [0]}}
        rows = records('x', 'C', [0], edits=(None,))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            aggregate_rows(rows + [copy.deepcopy(rows[0])], population, drag_indices=(0, 1))
        rows[0]['editing_seed'] = 0
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            aggregate_rows(rows, population, drag_indices=(0, 1))

    def test_category_macro_does_not_weight_large_categories_more(self):
        means, samples, _ = paired_bootstrap({'A': np.array([[0.], [1.], [1.], [1.]])},
                                             ['small', 'large', 'large', 'large'], draws=100, seed=0)
        self.assertEqual(means['A'][0], .5)
        np.testing.assert_array_equal(samples['A'], .5 * np.ones((100, 1)))

    def test_paired_draws_cancel_heterogeneous_object_offsets(self):
        a = np.array([[0., 100.], [1000., 50.], [10., 2.], [2000., 800.]])
        difference = np.array([3., -.25])
        means, samples, index_hash = paired_bootstrap({'A': a, 'B': a + difference},
                                                      ['x', 'x', 'y', 'y'], draws=2000, seed=0)
        np.testing.assert_allclose(samples['B'] - samples['A'],
                                   np.broadcast_to(difference, (2000, 2)), atol=1e-12)
        np.testing.assert_allclose(means['B'] - means['A'], difference, atol=1e-12)
        _, repeated, repeated_hash = paired_bootstrap({'A': a, 'B': a + difference},
                                                      ['x', 'x', 'y', 'y'], draws=2000, seed=0)
        self.assertEqual(index_hash, repeated_hash)
        np.testing.assert_array_equal(samples['A'], repeated['A'])

    def test_nonfinite_metrics_and_wrong_categories_are_rejected(self):
        population = {'x': {'category': 'C', 'targets': [0]}}
        rows = records('x', 'C', [0], edits=(None,))
        rows[0]['metrics']['balanced_error'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            aggregate_rows(rows, population, drag_indices=(0, 1))
        rows = records('x', 'wrong', [0], edits=(None,))
        with self.assertRaisesRegex(ValueError, 'category'):
            aggregate_rows(rows, population, drag_indices=(0, 1))


if __name__ == '__main__':
    unittest.main()
