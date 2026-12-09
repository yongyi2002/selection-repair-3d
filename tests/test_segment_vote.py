"""Checks for the segment-then-vote baseline."""
import unittest

import numpy as np

from srepair.baselines.segment_vote import normal_segments, oracle_segments, vote


def two_planes(n=20):
    """A floor (z=0) and a wall (x=0) meeting at a right angle."""
    grid = np.linspace(0.05, 1.0, n)
    a, b = np.meshgrid(grid, grid)
    floor = np.stack([a.ravel(), b.ravel(), np.zeros(a.size)], axis=1)
    wall = np.stack([np.zeros(a.size), b.ravel(), a.ravel()], axis=1)
    return np.concatenate([floor, wall]), a.size


class SegmentVoteTests(unittest.TestCase):
    def test_perpendicular_planes_split_and_flat_plane_stays_whole(self):
        points, half = two_planes()
        labels = normal_segments(points, k=16, max_angle_deg=30, min_size=8)
        floor, wall = labels[:half], labels[half:]
        # Each plane is dominated by one segment, and the two segments differ.
        floor_label = np.bincount(floor).argmax()
        wall_label = np.bincount(wall).argmax()
        self.assertNotEqual(floor_label, wall_label)
        self.assertGreater((floor == floor_label).mean(), 0.8)
        self.assertGreater((wall == wall_label).mean(), 0.8)
        self.assertEqual(len(np.unique(normal_segments(points[:half], 16, 30, 8))), 1)

    def test_small_segments_are_merged(self):
        points, _ = two_planes()
        labels = normal_segments(points, k=16, max_angle_deg=30, min_size=8)
        self.assertTrue((np.bincount(labels) >= 8).all())
        self.assertEqual(labels.min(), 0)
        self.assertEqual(len(np.unique(labels)), labels.max() + 1)

    def test_vote_uses_visible_points_only(self):
        labels = np.array([0, 0, 0, 1, 1])
        raw = np.array([[1.0, 0.0, 0.0, 0.2, 0.0]])
        visible = np.array([[True, True, False, True, False]])
        scores = vote(raw, visible, labels)
        np.testing.assert_allclose(scores, [[0.5, 0.5, 0.5, 0.2, 0.2]])

    def test_segment_without_visible_points_scores_zero(self):
        labels = np.array([0, 0, 1, 1])
        raw = np.array([[0.9, 0.9, 0.0, 0.0]])
        visible = np.array([[True, True, False, False]])
        np.testing.assert_allclose(vote(raw, visible, labels), [[0.9, 0.9, 0.0, 0.0]])

    def test_oracle_segments_follow_instances(self):
        masks = np.array([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0]], dtype=bool)
        labels = oracle_segments(masks)
        # Point 1 belongs to the first instance; points 3-4 form the uncovered segment.
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[1], labels[2])
        self.assertEqual(labels[3], labels[4])
        self.assertEqual(len(np.unique(labels)), 3)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            normal_segments(np.zeros((5, 2)))
        with self.assertRaises(ValueError):
            vote(np.zeros((1, 3)), np.zeros((1, 4), dtype=bool), np.zeros(3, dtype=int))


if __name__ == "__main__":
    unittest.main()
