"""Synthetic oracle checks against the unchanged scalar scorer and B features.

No checkpoints, real object files, solver or model forward is used here.
"""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from srepair.edit.b_data import EditObjects
from srepair.edit.c_editor_replay import batch_metrics, features, metric_context
from srepair.edit.c_metrics import evaluate_drag


def fixture(points=None, controls=None):
    rng = np.random.default_rng(847)
    x = rng.normal(size=(17, 3)) if points is None else np.asarray(points, np.float64)
    h = float(np.ptp(x[:, 1]))
    target = np.arange(len(x)) < 6
    c = np.array([0, 7] if controls is None else controls, np.int64)
    directions = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                           [0, 0, 1], [0, 0, -1], [1, 0, 1], [-1, 0, -1]], np.float64)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    drags = np.concatenate([directions * (.05 * h), directions * (.15 * h)])
    weight = np.where(target, 1., .2)
    reference = x[None] + drags[:, None] * weight[None, :, None]
    reference[:, c] = x[c][None] + drags[:, None]
    raw = reference + rng.normal(size=reference.shape) * (.015 * h)
    pred = raw.copy()
    pred[:, c] = x[c][None] + drags[:, None]
    edges = np.array([(i, j) for i in range(len(x)) for j in range(i + 1, len(x))], np.int64)
    return x, target, c, drags, reference, raw, pred, edges


class ReplayMetricParityTest(unittest.TestCase):
    def check_scalar_oracle(self, data):
        x, target, controls, drags, reference, raw, pred, edges = data
        observed = batch_metrics(x, raw, pred, reference, drags, controls,
                                 metric_context(x, target, edges))
        for i, drag in enumerate(drags):
            expected = evaluate_drag(x, pred[i], reference[i], target, drag, edges=edges,
                                     control_indices=controls, raw_predicted_positions=raw[i])['metrics']
            self.assertEqual(set(observed[i]), set(expected))
            for name in expected:
                self.assertAlmostEqual(observed[i][name], expected[name], delta=1e-12,
                                       msg=f'drag={i} metric={name}')
        return observed

    def test_random_geometry_all_sixteen_drags_and_off_target_control(self):
        rows = self.check_scalar_oracle(fixture())
        self.assertTrue(all(r['control_error'] == 0 for r in rows))
        self.assertTrue(any(r['raw_control_error'] > 0 for r in rows))

    def test_overshoot_is_absolute_completion_guard(self):
        x, target, c, drags, ref, raw, pred, edges = fixture(controls=[7])
        raw = x[None] + 2 * (ref - x[None])
        pred = raw.copy(); pred[:, c] = x[c][None] + drags[:, None]
        rows = self.check_scalar_oracle((x, target, c, drags, ref, raw, pred, edges))
        for r in rows:
            self.assertAlmostEqual(r['completion'], 2., delta=1e-12)
            self.assertAlmostEqual(r['completion_deviation'], 1., delta=1e-12)

    def test_no_background_edges_has_zero_distortion(self):
        x, target, c, drags, ref, raw, pred, _ = fixture()
        edges = np.array([(0, j) for j in range(1, len(x))], np.int64)
        rows = self.check_scalar_oracle((x, target, c, drags, ref, raw, pred, edges))
        self.assertTrue(all(r['local_distortion'] == 0 for r in rows))

    def test_no_far_background_has_zero_far_displacement(self):
        rng = np.random.default_rng(12)
        x = rng.normal(scale=.02, size=(17, 3)); x[0] = [0, 0, 0]; x[1] = [0, 10, 0]
        data = fixture(points=x)
        rows = self.check_scalar_oracle(data)
        self.assertTrue(all(r['far_background_displacement'] == 0 for r in rows))

    def test_symmetric_duplicate_edges_and_zero_length_floor(self):
        data = list(fixture()); x, target, c, drags, ref, raw, pred, edges = data
        x[14] = x[13]
        # Regenerate reference/prediction around the modified rest geometry.
        x, target, c, drags, ref, raw, pred, edges = fixture(points=x)
        raw[:, 14] = raw[:, 13]
        raw[:, 14, 0] += 1e-9 * np.ptp(x[:, 1])
        pred = raw.copy(); pred[:, c] = x[c][None] + drags[:, None]
        edges = np.concatenate([edges, edges[:, ::-1], edges[:7]])
        self.check_scalar_oracle((x, target, c, drags, ref, raw, pred, edges))

    def test_75_and_78_feature_columns_match_native_exactly(self):
        rng = np.random.default_rng(22)
        x, target, controls, drags, ref, raw, pred, edges = fixture()
        a = {'xyz': x, 'height': float(np.ptp(x[:, 1])),
             'neighbors': cKDTree(x).query(x, k=16)[1],
             'feat_vis': rng.random(len(x)) > .3,
             'dino': rng.normal(size=(len(x), 64)).astype(np.float32), 'gt': target}
        store = SimpleNamespace(object=lambda oid: a)
        mask = rng.random(len(x))
        lengths = np.linalg.norm(drags, axis=1)
        for soft in (None, ref):
            observed = features(a, mask, drags, controls, soft)
            expected = np.stack([EditObjects.features(
                store, 'synthetic', mask, drags[d], controls,
                None if soft is None else (soft[d] - x) / lengths[d]) for d in range(16)])
            np.testing.assert_array_equal(observed, expected)
            self.assertEqual(observed.shape, (16, len(x), 75 if soft is None else 78))
            a['gt'] = ~a['gt']
            np.testing.assert_array_equal(observed, features(a, mask, drags, controls, soft))


if __name__ == '__main__':
    unittest.main()
