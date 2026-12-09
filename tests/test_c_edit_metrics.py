"""Synthetic revision-4 metric semantics; never loads project object data."""
import copy
import unittest
import numpy as np

from srepair.edit.c_metrics import evaluate_drag, aggregate_records


class DragMetricTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 0., 0.], [0., 1., 0.], [2., 0., 0.],
                           [2., 1., 0.], [2., 0., 0.], [2., .5, 1.]])
        self.g = np.array([1, 1, 0, 0, 0, 0], dtype=bool)
        self.drag = np.array([.25, 0., 0.])
        self.ref = self.x + self.g[:, None] * self.drag
        self.edges = np.array([[2, 3], [3, 2], [2, 4], [0, 2]], dtype=int)

    def evaluate(self, pred, **kw):
        return evaluate_drag(self.x, pred, self.ref, self.g, self.drag,
                             edges=kw.pop('edges', self.edges), **kw)

    def test_reference_zero_motion_and_overshoot_have_distinct_completion(self):
        ideal = self.evaluate(self.ref)['metrics']
        zero = self.evaluate(self.x)['metrics']
        over = self.evaluate(self.x + 2 * self.g[:, None] * self.drag)['metrics']
        self.assertEqual(ideal['balanced_error'], 0.)
        self.assertEqual(ideal['completion'], 1.)
        self.assertEqual(ideal['completion_deviation'], 0.)
        self.assertEqual(zero['balanced_error'], .5)
        self.assertEqual(zero['completion'], 0.)
        self.assertEqual(over['completion'], 2.)
        self.assertEqual(over['completion_deviation'], 1.)
        negative = self.evaluate(self.x - self.g[:, None] * self.drag)['metrics']
        self.assertEqual(negative['completion'], -1.)
        self.assertEqual(negative['completion_deviation'], 2.)

    def test_primary_averages_region_rms_not_region_mse_or_point_counts(self):
        pred = self.ref.copy()
        pred[0] += 4 * self.drag
        pred[~self.g] += self.drag
        m = self.evaluate(pred)['metrics']
        self.assertAlmostEqual(m['target_error'], np.sqrt(8.))
        self.assertAlmostEqual(m['background_error'], 1.)
        self.assertAlmostEqual(m['balanced_error'], .5 * (np.sqrt(8.) + 1.))
        self.assertNotAlmostEqual(m['balanced_error'], np.sqrt((8. + 1.) / 2))

    def test_forced_off_target_control_is_in_background_diagnostic(self):
        ref = self.ref.copy()
        ref[2] += self.drag
        out = evaluate_drag(self.x, ref, ref, self.g, self.drag,
                            edges=np.empty((0, 2), dtype=int), control_indices=[0, 2],
                            raw_predicted_positions=self.x)
        self.assertEqual(out['metrics']['balanced_error'], 0.)
        self.assertEqual(out['metrics']['far_background_displacement'], .5)
        self.assertEqual(out['metrics']['control_error'], 0.)
        self.assertEqual(out['metrics']['raw_control_error'], 1.)
        self.assertEqual(out['counts']['far_background_points'], 4)

    def test_distortion_background_edges_are_undirected_once_and_zero_floor(self):
        pred = self.ref.copy()
        pred[3, 1] += 1.
        out = self.evaluate(pred)
        # (2,3) doubles in length; (2,4) is an unchanged zero-length edge.
        self.assertEqual(out['counts']['background_edges'], 2)
        self.assertEqual(out['counts']['zero_length_background_edges'], 1)
        self.assertEqual(out['metrics']['local_distortion'], .5)
        pred[4, 0] += .1
        changed = self.evaluate(pred)['metrics']['local_distortion']
        self.assertAlmostEqual(changed, .5 * (1. + .1 / 1e-8))

    def test_empty_background_edge_and_far_sets_are_zero_not_nan(self):
        x = np.array([[0., 0., 0.], [0., 1., 0.], [.01, .1, 0.]])
        g = np.array([1, 1, 0], dtype=bool)
        ref = x + g[:, None] * self.drag
        out = evaluate_drag(x, ref, ref, g, self.drag, edges=np.array([[0, 1], [1, 2]], dtype=int))
        self.assertEqual(out['counts']['background_edges'], 0)
        self.assertEqual(out['metrics']['local_distortion'], 0.)
        self.assertEqual(out['counts']['far_background_points'], 0)
        self.assertEqual(out['metrics']['far_background_displacement'], 0.)

    def test_shared_input_invalidity_rejected_instead_of_method_row_deletion(self):
        for target in [np.zeros(6), np.ones(6)]:
            with self.assertRaises(ValueError):
                evaluate_drag(self.x, self.ref, self.ref, target, self.drag, edges=self.edges)
        with self.assertRaises(ValueError):
            evaluate_drag(self.x, self.ref, self.x, self.g, self.drag, edges=self.edges)
        with self.assertRaises(ValueError):
            evaluate_drag(self.x, self.ref, self.ref, self.g, np.zeros(3), edges=self.edges)
        with self.assertRaises(ValueError):
            self.evaluate(self.ref, object_height=2.)
        nan = self.ref.copy()
        nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.evaluate(nan)

    def test_input_arrays_preserved_and_control_bounds_checked(self):
        x, ref, edges = self.x.copy(), self.ref.copy(), self.edges.copy()
        self.evaluate(self.ref, control_indices=[0, 0])
        np.testing.assert_array_equal(self.x, x)
        np.testing.assert_array_equal(self.ref, ref)
        np.testing.assert_array_equal(self.edges, edges)
        with self.assertRaises(ValueError):
            self.evaluate(self.ref, control_indices=[len(self.x)])
        with self.assertRaises(ValueError):
            self.evaluate(self.ref, raw_predicted_positions=self.x)


class AggregationTests(unittest.TestCase):
    @staticmethod
    def records(editing=True):
        rows = []
        for oid, category, base, targets in [('a', 'A', 0., [0, 1]), ('b', 'A', 0., [0]), ('c', 'B', 20., [0])]:
            for es in (range(3) if editing else [None]):
                for rs in range(3):
                    for target in targets:
                        for drag in range(2):
                            r = {'object_id': oid, 'category': category, 'target_id': target,
                                 'repair_seed': rs, 'drag_index': drag,
                                 'metrics': {'balanced_error': base + 10 * target + rs + drag + (2 * es if es is not None else 0)}}
                            if editing:
                                r['editing_seed'] = es
                            rows.append(r)
        return rows

    def aggregate(self, rows, **kw):
        return aggregate_records(rows, expected_drag_indices=(0, 1),
                                 expected_editing_seeds=kw.pop('expected_editing_seeds', (0, 1, 2)), **kw)

    def test_exact_hierarchy_full_crossing_and_equal_categories(self):
        result = self.aggregate(self.records(), expected_targets={'a': [0, 1], 'b': [0], 'c': [0]}, expected_categories=['A', 'B'])
        # a: target mean5 + repair1 + editing2 + drag.5 =8.5; b=3.5;c=23.5.
        self.assertEqual(result['objects']['a']['metrics']['balanced_error'], 8.5)
        self.assertEqual(result['categories']['A']['metrics']['balanced_error'], 6.)
        self.assertEqual(result['mean']['balanced_error'], 14.75)
        self.assertEqual(result['counts']['objects'], 3)
        self.assertEqual(result['counts']['targets'], 4)
        self.assertFalse(result['bootstrap_performed'])

    def test_missing_cell_duplicate_and_missing_entire_target_rejected(self):
        rows = self.records()
        with self.assertRaises(ValueError):
            self.aggregate(rows[:-1])
        with self.assertRaises(ValueError):
            self.aggregate(rows + [copy.deepcopy(rows[0])])
        removed = [r for r in rows if not (r['object_id'] == 'a' and r['target_id'] == 1)]
        with self.assertRaises(ValueError):
            self.aggregate(removed, expected_targets={'a': [0, 1], 'b': [0], 'c': [0]})
        with self.assertRaises(ValueError):
            self.aggregate(rows, expected_categories=['A', 'B', 'missing'])

    def test_baseline_has_repair_axis_but_no_fabricated_editor_seeds(self):
        result = self.aggregate(self.records(editing=False), expected_editing_seeds=None)
        self.assertEqual(result['mean']['balanced_error'], 12.75)
        self.assertEqual(result['counts']['editing_network_seeds'], [])
        with self.assertRaises(ValueError):
            self.aggregate(self.records(editing=False))

    def test_raw_deterministic_one_condition_and_invalid_metric(self):
        rows = [{'object_id': 'a', 'category': 'A', 'target_id': 0, 'drag_index': d,
                 'repair_seed': 'deterministic', 'metrics': {'balanced_error': float(d)}} for d in range(2)]
        result = self.aggregate(rows, expected_repair_seeds=['deterministic'], expected_editing_seeds=None,
                                expected_targets={'a': [0], 'excluded': []})
        self.assertEqual(result['mean']['balanced_error'], .5)
        self.assertEqual(result['counts']['excluded_zero_valid_target_objects'], ['excluded'])
        rows[0]['metrics']['balanced_error'] = float('nan')
        with self.assertRaises(ValueError):
            self.aggregate(rows, expected_repair_seeds=['deterministic'], expected_editing_seeds=None)


if __name__ == '__main__':
    unittest.main()
