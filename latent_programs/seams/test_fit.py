"""Tests requiring optional training dependencies."""

import unittest

import numpy as np

from contours.fit import average

from .cut import segment
from .refine import alignment
from .score import boundary_f1


class TestFit(unittest.TestCase):
    def test_cut(self):
        shape = (15, 24)
        source = np.zeros(shape)
        source[:, 0] = 110
        source[:, -1] = -110
        vertical = np.full(shape, 2.0)
        horizontal = np.full(shape, 5.0)
        horizontal[:, 6] = 0.5
        mask = segment(source, [vertical, horizontal])
        self.assertTrue(mask[:, :7].all())
        self.assertFalse(mask[:, 7:].any())
        moved = np.roll(horizontal, 4, axis=1)
        other = segment(source, [vertical, moved])
        self.assertEqual(other.sum(), 11 * 15)
        values = boundary_f1(mask, np.stack([mask, other, np.zeros_like(mask)]))
        self.assertEqual(values[0], 1)
        self.assertTrue(0 < values[1] < 1)
        self.assertEqual(values[2], 0)

    def test_mean_pose(self):
        views = np.random.default_rng(275).normal(115, 45, (3, 192, 192, 3)).astype("f")
        shifts = alignment(views)
        self.assertLessEqual(float(np.linalg.norm(shifts, axis=3).max()), 9.00001)
        self.assertLess(float(abs(average(shifts)).max()), 2e-6)
