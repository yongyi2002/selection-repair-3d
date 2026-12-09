"""Analytic synthetic controls; no real dataset, checkpoint or test-split access."""
import json
import unittest

import numpy as np

from srepair.eval.lbs_edit import apply_lbs, bend, evaluate_edit, stretch


class LbsEditTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([
            [-1, 0, -.2], [-1, 1, .2], [-1, 2, 0], [-1, 3, .1],
            [1, 0, -.2], [1, 1, .2], [1, 2, 0], [1, 3, .1],
        ], dtype=float)
        self.target = np.arange(8) < 4
        self.pivot = np.array([-1., 0., 0.])
        self.transformed = stretch(self.points, pivot=self.pivot)

    def test_stretch_analytic_and_input_unchanged(self):
        original = self.points.copy()
        result = stretch(self.points, factor=1.2, axis=(0, 5, 0), pivot=(0, 1, 0))
        expected = self.points.copy()
        expected[:, 1] = 1 + 1.2 * (self.points[:, 1] - 1)
        np.testing.assert_allclose(result, expected)
        np.testing.assert_array_equal(self.points, original)

    def test_bend_angle_at_pivot_and_span(self):
        points = np.array([[0., 0, 0], [0., 1, 0], [0., 2, 0]])
        result = bend(points, angle_degrees=90, span=1)
        np.testing.assert_allclose(result, [[0, 0, 0], [-1, 0, 0], [-2, 0, 0]], atol=1e-14)

    def test_lbs_is_exact_weighted_displacement(self):
        weights = np.linspace(0, 1, len(self.points))
        result = apply_lbs(self.points, weights, self.transformed)
        np.testing.assert_allclose(result, self.points + weights[:, None] * (self.transformed - self.points))
        np.testing.assert_array_equal(apply_lbs(self.points, np.zeros(8), self.transformed), self.points)
        np.testing.assert_allclose(apply_lbs(self.points, np.ones(8), self.transformed), self.transformed)

    def test_gt_reference_passes_both_operators(self):
        operations = [self.transformed, bend(self.points, pivot=self.pivot, span=3)]
        for transformed in operations:
            with self.subTest(operation=transformed):
                result = evaluate_edit(self.points, self.target, self.target, transformed)
                self.assertTrue(result['valid'])
                self.assertTrue(result['success'])
                self.assertAlmostEqual(result['completion'], 1)
                self.assertEqual(result['target_nrmse'], 0)
                self.assertEqual(result['non_target_rms'], 0)
                json.dumps(result, allow_nan=False)

    def test_empty_prediction_fails_without_claiming_no_harm_is_success(self):
        result = evaluate_edit(self.points, np.zeros(8), self.target, self.transformed)
        self.assertTrue(result['valid'])
        self.assertFalse(result['success'])
        self.assertEqual(result['completion'], 0)
        self.assertEqual(result['target_nrmse'], 1)
        self.assertEqual(result['non_target_rms'], 0)

    def test_all_selected_fails_background_protection(self):
        result = evaluate_edit(self.points, np.ones(8), self.target, self.transformed)
        self.assertEqual(result['completion'], 1)
        self.assertEqual(result['target_nrmse'], 0)
        self.assertGreater(result['non_target_rms_over_height'], .002)
        self.assertFalse(result['success'])

    def test_wrong_side_fails(self):
        result = evaluate_edit(self.points, ~self.target, self.target, self.transformed)
        self.assertEqual(result['completion'], 0)
        self.assertEqual(result['target_nrmse'], 1)
        self.assertGreater(result['non_target_rms'], 0)
        self.assertFalse(result['success'])

    def test_soft_completion_measures_requested_motion(self):
        result = evaluate_edit(self.points, .9 * self.target, self.target, self.transformed)
        self.assertAlmostEqual(result['completion'], .9)
        self.assertAlmostEqual(result['target_nrmse'], .1)
        self.assertTrue(result['success'])
        weak = evaluate_edit(self.points, .5 * self.target, self.target, self.transformed)
        self.assertAlmostEqual(weak['target_nrmse'], .5)
        self.assertFalse(weak['checks']['completion'])
        self.assertFalse(weak['success'])

    def test_completion_is_energy_weighted_not_point_mean(self):
        weights = np.array([0., 1, 0, 1, 0, 0, 0, 0])
        result = evaluate_edit(self.points, weights, self.target, self.transformed)
        self.assertAlmostEqual(result['completion'], (1 + 9) / (1 + 4 + 9))
        self.assertAlmostEqual(result['target_nrmse'], np.sqrt(4 / 14))

    def test_full_object_target_has_zero_background_rms(self):
        target = np.ones(8, dtype=bool)
        result = evaluate_edit(self.points, target, target, self.transformed)
        self.assertTrue(result['valid'])
        self.assertTrue(result['success'])
        self.assertEqual(result['n_non_target'], 0)
        self.assertEqual(result['non_target_rms'], 0)

    def test_degenerate_cases_are_not_successes_and_are_json_safe(self):
        cases = [
            (self.points, np.zeros(8), self.transformed, 'empty_target'),
            (self.points, self.target, self.points, 'zero_or_tiny_reference_displacement'),
            (self.points, self.target, stretch(self.points, factor=1 + 1e-12),
             'zero_or_tiny_reference_displacement'),
        ]
        flat = self.points.copy(); flat[:, 1] = 0
        cases.append((flat, self.target, stretch(flat, axis=(1, 0, 0)), 'zero_object_height'))
        for points, target, transformed, reason in cases:
            with self.subTest(reason=reason):
                result = evaluate_edit(points, target, target, transformed)
                self.assertFalse(result['valid'])
                self.assertFalse(result['success'])
                self.assertEqual(result['invalid_reason'], reason)
                self.assertIsNone(result['completion'])
                self.assertIsNone(result['target_nrmse'])
                json.dumps(result, allow_nan=False)

    def test_height_axis_is_explicit_and_override_is_recorded(self):
        flat = self.points.copy(); flat[:, 1] = 0
        transformed = stretch(flat, axis=(1, 0, 0))
        alternate = evaluate_edit(flat, self.target, self.target, transformed, height_axis=(1, 0, 0))
        self.assertTrue(alternate['success'])
        self.assertEqual(alternate['object_height'], 2)
        explicit = evaluate_edit(flat, self.target, self.target, transformed, object_height=4)
        self.assertTrue(explicit['success'])
        self.assertEqual(explicit['height_source'], 'explicit')

    def test_rigid_frame_equivariance_for_both_operators_and_metrics(self):
        a, b = np.deg2rad([37, 21])
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        rotation = rz @ rx
        offset = np.array([4., -3., 2.])
        moved = self.points @ rotation.T + offset
        pivot = rotation @ self.pivot + offset
        up, rotation_axis = rotation @ np.array([0., 1, 0]), rotation @ np.array([0., 0, 1])
        weights = .9 * self.target + .0001 * ~self.target
        operations = [
            (stretch(self.points, pivot=self.pivot), stretch(moved, pivot=pivot, axis=up)),
            (bend(self.points, pivot=self.pivot, span=3),
             bend(moved, pivot=pivot, axis=up, bend_axis=rotation_axis, span=3)),
        ]
        for original_t, moved_t in operations:
            np.testing.assert_allclose(moved_t, original_t @ rotation.T + offset, atol=1e-14)
            first = evaluate_edit(self.points, weights, self.target, original_t)
            second = evaluate_edit(moved, weights, self.target, moved_t, height_axis=up)
            for key in ['completion', 'target_nrmse', 'non_target_rms', 'object_height']:
                self.assertAlmostEqual(first[key], second[key], places=12)
            self.assertEqual(first['success'], second['success'])

    def test_normalized_metrics_do_not_change_with_coordinate_units(self):
        weights = .9 * self.target + .0001 * ~self.target
        first = evaluate_edit(self.points, weights, self.target, self.transformed)
        second = evaluate_edit(7 * self.points, weights, self.target, 7 * self.transformed)
        for key in ['completion', 'target_nrmse', 'non_target_rms_over_height']:
            self.assertAlmostEqual(first[key], second[key])
        self.assertAlmostEqual(second['non_target_rms'], 7 * first['non_target_rms'])
        self.assertEqual(first['success'], second['success'])

    def test_invalid_values_shapes_and_configuration_raise(self):
        for weights in [np.zeros((8, 1)), np.ones(7), np.full(8, np.nan), np.full(8, -.1), np.full(8, 1.1)]:
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    apply_lbs(self.points, weights, self.transformed)
        for target in [np.full(8, .5), np.ones(7)]:
            with self.assertRaises(ValueError):
                evaluate_edit(self.points, self.target, target, self.transformed)
        bad = self.points.copy(); bad[0, 0] = np.inf
        for points in [bad, np.zeros((0, 3)), np.zeros((8, 2)), np.ones((8, 3), complex)]:
            with self.assertRaises(ValueError):
                stretch(points)
        with self.assertRaises(ValueError):
            apply_lbs(self.points, self.target, self.transformed[:-1])
        bad_transformed = self.transformed.copy(); bad_transformed[0, 0] = np.nan
        with self.assertRaises(ValueError):
            apply_lbs(self.points, self.target, bad_transformed)
        for kwargs in [{'axis': [0, 0, 0]}, {'pivot': [0, 0]}, {'factor': 0}, {'factor': np.nan}]:
            with self.assertRaises(ValueError):
                stretch(self.points, **kwargs)
        for kwargs in [{'span': 0}, {'angle_degrees': np.inf}, {'bend_axis': [0, 1, 0]}]:
            with self.assertRaises(ValueError):
                bend(self.points, **kwargs)
        for kwargs in [{'object_height': 0}, {'height_axis': [0, 0, 0]},
                       {'completion_range': [.9, .8]}, {'max_target_nrmse': -1},
                       {'max_non_target_rms_ratio': np.nan}, {'min_target_rms_ratio': -1}]:
            with self.assertRaises(ValueError):
                evaluate_edit(self.points, self.target, self.target, self.transformed, **kwargs)

    def test_normalization_overflow_cannot_emit_infinity(self):
        with self.assertRaises(ValueError):
            evaluate_edit(self.points, np.ones(8), self.target, self.transformed, object_height=1e-320)


if __name__ == '__main__':
    unittest.main()
