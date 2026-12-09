"""B's editing-network data rules, loss and residual initialization."""
import unittest

import numpy as np
import torch

from srepair.edit.b_data import SOURCE_PROBS, SOURCES, draw_source, perturb_gt
from srepair.edit.b_networks import EditNet, balanced_loss, clamp_controls


class SourceDraws(unittest.TestCase):
    def test_deterministic_and_close_to_registered_mix(self):
        draws = [draw_source(0, f'obj{i % 97}', i // 97, i % 16) for i in range(20000)]
        self.assertEqual(draws[:50], [draw_source(0, f'obj{i % 97}', i // 97, i % 16) for i in range(50)])
        freq = np.array([sum(s == name for s, _ in draws) for name in SOURCES]) / len(draws)
        np.testing.assert_allclose(freq, SOURCE_PROBS, atol=0.015)
        changes = [c for s, c in draws if s == 'gt_perturbed']
        self.assertTrue(all(c in ('local_noise', 'missed_patch', 'extra_patch') for c in changes))
        self.assertTrue(all(c is None for s, c in draws if s != 'gt_perturbed'))

    def test_missing_source_is_redrawn_among_available(self):
        draws = [draw_source(0, 'o', t, d, available=('raw', 'sim', 'gt_perturbed'))[0]
                 for t in range(200) for d in range(16)]
        self.assertNotIn('crossfit', draws)
        self.assertAlmostEqual(draws.count('raw') / len(draws), 0.4, delta=0.03)

    def test_gt_perturbations(self):
        rng = np.random.default_rng(0)
        xyz = rng.normal(size=(2048, 3))
        gt = xyz[:, 0] > 0
        noisy = perturb_gt(gt, xyz, 'local_noise', np.random.default_rng(1))
        self.assertTrue(((noisy >= 0) & (noisy <= 1)).all() and not np.array_equal(noisy, gt))
        missed = perturb_gt(gt, xyz, 'missed_patch', np.random.default_rng(2))
        extra = perturb_gt(gt, xyz, 'extra_patch', np.random.default_rng(2))
        changed = (missed != extra)
        self.assertAlmostEqual(changed.mean(), 0.2, delta=0.01)
        self.assertTrue(np.all(missed[changed] == 0) and np.all(extra[changed] == 1))


class LossAndNetworks(unittest.TestCase):
    def test_balanced_loss_matches_definition(self):
        g = torch.Generator().manual_seed(0)
        u, ref = torch.randn(2, 50, 3, generator=g), torch.randn(2, 50, 3, generator=g)
        target = torch.zeros(2, 50, dtype=torch.bool)
        target[:, :10] = True
        sq = ((u - ref) ** 2).sum(-1)
        manual = 0.5 * (sq[:, :10].mean(1) + sq[:, 10:].mean(1))
        self.assertAlmostEqual(float(balanced_loss(u, ref, target)), float(manual.mean()), places=5)
        self.assertEqual(float(balanced_loss(ref, ref, target)), 0.0)

    def test_clamp_controls(self):
        u = torch.zeros(2, 5, 3)
        out = clamp_controls(u, [torch.tensor([1, 3]), torch.tensor([0])],
                             [torch.tensor([1., 0, 0]), torch.tensor([0, 1., 0])])
        self.assertTrue(torch.equal(out[0, [1, 3]], torch.tensor([[1., 0, 0]] * 2)))
        self.assertTrue(torch.equal(out[1, 0], torch.tensor([0, 1., 0])))
        self.assertEqual(float(u.abs().sum()), 0.0)

    def test_untrained_network_b_reproduces_comparator_input(self):
        torch.manual_seed(0)
        x = torch.randn(2, 300, 78)
        net = EditNet(78, residual=True)
        self.assertTrue(torch.equal(net(x), x[..., -3:]))
        self.assertEqual(EditNet(75)(x[..., :75]).shape, (2, 300, 3))


if __name__ == '__main__':
    unittest.main()
