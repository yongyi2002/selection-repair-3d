"""Synthetic-only checks of the registered comparators; no dataset access."""
import unittest

import numpy as np

from srepair.edit import _frozen_drag_solver as frozen
from srepair.edit.c_comparators import (
    ITERATIONS, ENERGY_CONVENTION, prepare_graph, hard_constraints,
    lbs_drag, hard_arap_drag, prepare_soft_arap, soft_arap_drag,
)


def ring_points():
    return np.array([[x, y, z] for x in (0., .1, 1.)
                     for y in (0., .5, 1.) for z in (0., .5, 1.)])


class Comparators(unittest.TestCase):
    def setUp(self):
        self.points = ring_points()
        self.graph = prepare_graph(self.points)
        self.mask = self.points[:, 0] == 0
        self.controls = np.array([0, 0, 14], dtype=np.int64)
        self.drag = np.array([.025, .04, -.01])

    def test_graph_is_teacher_graph_and_does_not_alias_input(self):
        original = self.points.copy()
        expected = frozen.Graph(self.points.copy(), 8)
        np.testing.assert_array_equal(self.graph.e, expected.e)
        np.testing.assert_array_equal(self.graph.L.toarray(), expected.L.toarray())
        self.points[:] = 99
        np.testing.assert_array_equal(self.graph.p, original)
        self.assertEqual(ITERATIONS, 20)

    def test_controls_do_not_expand_anchor_distance_support(self):
        con = hard_constraints(self.graph, self.mask, self.controls, 1.)
        self.assertTrue(con.handle[14])  # Off-target ring point is a handle.
        far_control = np.array([18], dtype=np.int64)
        con = hard_constraints(self.graph, self.mask, far_control, 1.)
        # Other x=1 points are still anchored despite proximity to this control.
        self.assertTrue(con.anchors[19])
        self.assertEqual(con.controls.sum(), 1)

    def test_empty_mask_anchors_every_noncontrol(self):
        con = hard_constraints(self.graph, np.zeros(len(self.points), bool), self.controls, 1.)
        np.testing.assert_array_equal(con.handle, con.controls)
        np.testing.assert_array_equal(con.anchors, ~con.controls)

    def test_lbs_hard_threshold_and_exact_offtarget_controls(self):
        p = np.full(len(self.points), .4)
        p[1] = .5
        result = lbs_drag(self.graph, p, self.controls, self.drag, .5)
        expected = self.graph.p.copy()
        expected[[0, 1, 14]] += self.drag
        np.testing.assert_array_equal(result.positions, expected)
        np.testing.assert_array_equal(self.graph.p, self.points)

    def test_hard_reference_matches_original_numerical_solver(self):
        con = hard_constraints(self.graph, self.mask, self.controls, 1.)
        self.assertGreater(np.sum(~(con.handle | con.anchors)), 0)
        expected = frozen.solve(self.graph, con.handle, con.anchors, self.drag, False, 20)
        got = hard_arap_drag(self.graph, self.mask.astype(float), self.controls, self.drag, .5, 1.)
        np.testing.assert_array_equal(got.positions, expected)
        np.testing.assert_array_equal(got.positions[con.anchors], self.graph.p[con.anchors])

    def test_no_anchors_whole_translation_precedes_component_rule(self):
        p = self.mask.astype(float)
        # With this explicit synthetic radius all non-handles are in the free ring.
        got = hard_arap_drag(self.graph, p, self.controls, self.drag, .5, height=100.)
        self.assertTrue(got.diagnostics['no_anchor_whole_translation'])
        self.assertEqual(got.diagnostics['identity_fixed_point_count'], 0)
        np.testing.assert_array_equal(got.positions, self.graph.p + self.drag)

    def test_disconnected_unconstrained_component_keeps_original_pose(self):
        local = np.array([[0., y, z] for y in (0., .004, .008)
                          for z in (0., .004, .008)])
        points = np.vstack([local, local + [.1, 0., 0.], local + [2., 1., 0.]])
        g = prepare_graph(points)
        p = np.r_[np.ones(9), np.zeros(18)]
        got = hard_arap_drag(g, p, np.array([0]), self.drag, .5)
        self.assertFalse(got.diagnostics['no_anchor_whole_translation'])
        self.assertEqual(got.diagnostics['identity_fixed_point_count'], 9)
        np.testing.assert_array_equal(got.positions[:9], points[:9] + self.drag)
        np.testing.assert_array_equal(got.positions[9:], points[9:])

    def test_soft_collinear_solution_matches_independent_dense_system(self):
        # Positive collinear edge lengths stay aligned, so proper rotations act
        # as identity on every rest edge. The nonlinear problem reduces exactly
        # to this independently assembled dense positional system, testing the
        # lambda/ARAP coefficient rather than duplicating the SVD implementation.
        points = np.column_stack([np.linspace(0., 1., 12), np.zeros((12, 2))])
        g = prepare_graph(points)
        p = np.linspace(.1, .9, 12)
        ids = np.array([0, 11]); free = np.arange(1, 11)
        d = np.array([.01, 0., 0.]); lh, la = 10., 1.
        matrix = g.L.toarray() + np.diag(lh * p + la * (1-p))
        rhs = lh * p[free, None] * d - matrix[np.ix_(free, ids)] @ np.broadcast_to(d, (2, 3))
        displacement = np.zeros_like(points); displacement[ids] = d
        displacement[free] = np.linalg.solve(matrix[np.ix_(free, free)], rhs)
        got = soft_arap_drag(g, p, ids, d, lh, la)
        np.testing.assert_allclose(got.positions, points + displacement, atol=3e-15, rtol=2e-14)
        self.assertIn('0.5', ENERGY_CONVENTION)

    def test_soft_all_one_is_global_translation_and_controls_are_exact(self):
        got = soft_arap_drag(self.graph, np.ones(len(self.points)), self.controls, self.drag, 10., 1.)
        # Twenty fixed iterations approach this zero-energy optimum; do not
        # change the registered iteration budget to force an exact solution.
        np.testing.assert_allclose(got.positions, self.graph.p + self.drag, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(got.positions[np.unique(self.controls)], self.graph.p[np.unique(self.controls)] + self.drag)

    def test_soft_reused_context_restarts_from_original_and_zero_drag_identity(self):
        p = np.linspace(0., 1., len(self.points))
        ctx = prepare_soft_arap(self.graph, p, self.controls, 1., 100.)
        first = ctx.solve(self.drag)
        zero = ctx.solve(np.zeros(3))
        repeated = ctx.solve(self.drag)
        self.assertFalse(first.diagnostics['factorization_reused'])
        self.assertTrue(repeated.diagnostics['factorization_reused'])
        np.testing.assert_array_equal(first.positions, repeated.positions)
        np.testing.assert_allclose(zero.positions, self.graph.p, atol=3e-14, rtol=0)

    def test_all_points_controlled_is_exact(self):
        ids = np.arange(len(self.points))
        got = soft_arap_drag(self.graph, np.zeros(len(self.points)), ids, self.drag, 1., 1.)
        np.testing.assert_array_equal(got.positions, self.graph.p + self.drag)
        self.assertEqual(got.diagnostics['iterations_performed'], 0)

    def test_reject_nonfinite_probabilities_indices_lambdas_and_geometry(self):
        bad = np.zeros(len(self.points)); bad[0] = np.nan
        for p in (bad, np.full(len(self.points), -0.01), np.full(len(self.points), 1.01)):
            with self.assertRaises(ValueError): prepare_soft_arap(self.graph, p, np.array([0]), 1., 1.)
        for ids in (np.array([], dtype=int), np.array([0.]), np.array([True]), np.array([-1]), np.array([len(self.points)])):
            with self.assertRaises(ValueError): lbs_drag(self.graph, self.mask, ids, self.drag, .5)
        for lh, la in ((0, 1), (1, -1), (np.inf, 1), (True, 1)):
            with self.assertRaises(ValueError): prepare_soft_arap(self.graph, self.mask, np.array([0]), lh, la)
        with self.assertRaises(ValueError): prepare_graph(np.zeros((8, 3)))
        with self.assertRaises(ValueError): hard_arap_drag(self.graph, self.mask, np.array([0]), self.drag, .5, height=0)
        with self.assertRaises(ValueError): lbs_drag(self.graph, self.mask, np.array([0]), [np.nan, 0, 0], .5)
        with self.assertRaises(ValueError): lbs_drag(self.graph, self.mask, np.array([0]), self.drag, 1.1)


if __name__ == '__main__':
    unittest.main()
