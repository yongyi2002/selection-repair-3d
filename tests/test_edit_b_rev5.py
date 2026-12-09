"""Revision-5 loss terms against C's guard metrics, and the zero-weight defaults."""
import unittest

import numpy as np
import torch

from srepair.edit.b_networks import guard_terms
from srepair.edit.b_train import EditConfig
from srepair.edit.c_comparators import prepare_graph
from srepair.edit.c_metrics import evaluate_drag


def case(seed, n=300, target_fraction=0.3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    target = np.zeros(n, bool)
    target[rng.choice(n, int(target_fraction * n), replace=False)] = True
    d = rng.normal(size=3) * 0.2
    length = float(np.linalg.norm(d))
    u_ref = np.where(target[:, None], d / length, 0.0) + rng.normal(scale=0.05, size=(n, 3))
    u = u_ref + rng.normal(scale=0.2, size=(n, 3))
    return x, target, d, length, u, u_ref


def terms(x, target, length, u, u_ref):
    edges = torch.from_numpy(np.ascontiguousarray(prepare_graph(x).e, dtype=np.int64))
    floor = 1e-8 * float(np.ptp(x[:, 1]))
    t = lambda a: torch.from_numpy(np.asarray(a, np.float64))[None]
    e, k = guard_terms(t(u), t(u_ref), torch.from_numpy(target)[None], t(x),
                       torch.tensor([length], dtype=torch.float64), [edges],
                       torch.tensor([floor], dtype=torch.float64))
    return float(e[0]), float(k[0]), edges


class GuardTerms(unittest.TestCase):
    def test_terms_equal_c_metrics(self):
        for seed in range(5):
            x, target, d, length, u, u_ref = case(seed)
            e, k, edges = terms(x, target, length, u, u_ref)
            m = evaluate_drag(x, x + length * u, x + length * u_ref, target, d, edges=edges.numpy())['metrics']
            self.assertAlmostEqual(e, m['local_distortion'], delta=1e-9)
            self.assertAlmostEqual(k, (m['completion'] - 1) ** 2, delta=1e-12)

    def test_empty_background_edge_set_gives_zero(self):
        x, target, d, length, u, u_ref = case(1)
        target[:] = True
        e, k, _ = terms(x, target, length, u, u_ref)
        self.assertEqual(e, 0.0)
        self.assertTrue(np.isfinite(k))

    def test_gradient_finite_when_edges_collapse(self):
        x, target, d, length, u, u_ref = case(2)
        u = torch.zeros((1, len(x), 3), dtype=torch.float64)
        # Collapse every point onto one location: all new edge lengths are zero.
        u[0] = torch.from_numpy(-x / length)
        u.requires_grad_(True)
        edges = torch.from_numpy(np.ascontiguousarray(prepare_graph(x).e, dtype=np.int64))
        floor = 1e-8 * float(np.ptp(x[:, 1]))
        e, k = guard_terms(u, torch.from_numpy(u_ref)[None], torch.from_numpy(target)[None],
                           torch.from_numpy(x)[None], torch.tensor([length], dtype=torch.float64),
                           [edges], torch.tensor([floor], dtype=torch.float64))
        (e.sum() + k.sum()).backward()
        self.assertTrue(torch.isfinite(u.grad).all())

    def test_zero_teacher_displacement_fails(self):
        x, target, d, length, u, u_ref = case(3)
        u_ref[target] = 0
        with self.assertRaises(RuntimeError):
            terms(x, target, length, u, u_ref)


class ConfigDefaults(unittest.TestCase):
    base = dict(network='A', manifest='m', objects='o', train_references='t', val_references='v',
                crossfit_index='c', base_run='b', repair_runs={'0': 'r', '1': 'r', '2': 'r'}, output='out')

    def test_defaults_are_revision_4(self):
        cfg = EditConfig(**self.base)
        self.assertEqual((cfg.alpha, cfg.beta, cfg.save_coordinates), (0.0, 0.0, False))

    def test_rejects_negative_or_nonfinite_weights(self):
        for bad in (-0.5, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                EditConfig(**self.base, alpha=bad)


if __name__ == '__main__':
    unittest.main()
