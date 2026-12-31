"""Synthetic geometry checks with no reference labels or model archive."""

import unittest

import numpy as np

from assembly.partition import _cut, _hierarchy, partition


class PartitionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(75)
        self.labels = np.repeat(np.arange(3), [40, 60, 52])
        self.points = rng.normal(size=(len(self.labels), 3)) * 0.02
        self.points[:, 1] += self.labels

    def test_components_and_replay(self):
        original = self.points.copy()
        p = partition(self.points)
        np.testing.assert_array_equal(p, self.labels)
        np.testing.assert_array_equal(partition(self.points), p)
        np.testing.assert_array_equal(self.points, original)
        np.testing.assert_array_equal(partition(2 * self.points + [1, -4, 0]), p)

    def test_recursive_refinement(self):
        for mode in ("axis", "fold", "height", "upright"):
            previous = np.zeros(len(self.points))
            for n, labels in enumerate(_hierarchy(self.points, mode, 4), 2):
                np.testing.assert_array_equal(np.unique(labels), np.arange(n))
                for k in range(n):
                    self.assertEqual(len(np.unique(previous[labels == k])), 1)
                previous = labels

    def test_cut_matches_exhaustive(self):
        ids = np.arange(20)
        x = ids[:, None]
        rng = np.random.default_rng(92)
        a, b = rng.integers(0, 20, (2, 100))
        w = rng.random(100)
        chosen, _ = _cut(ids, x, (a, b, w), [(0, 1)])

        def cost(k):
            return (1 + w[(a < k) != (b < k)].sum()) * (1 / k + 1 / (20 - k))

        self.assertEqual(len(chosen), min(range(4, 17), key=cost))

    def test_degenerate(self):
        for n in (1, 2, 3, 18):
            labels = partition(np.zeros((n, 3)))
            np.testing.assert_array_equal(np.unique(labels), np.arange(min(n, 3)))
        for invalid in (np.zeros((0, 3)), np.zeros((4, 2)), np.full((8, 3), np.nan)):
            with self.assertRaises(ValueError):
                partition(invalid)
