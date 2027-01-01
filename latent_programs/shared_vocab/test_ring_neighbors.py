"""Test an inferred sibling without letting it confirm further siblings."""

import unittest

import cv2 as cv
import numpy as np

from . import ring_neighbors
from .test_feedback import ring


class RadialTests(unittest.TestCase):
    def setUp(self):
        self.size = np.array([160, 100])
        self.rgb = np.zeros((100, 160, 3), "u1")
        self.rows = [ring(28), ring(56)]
        for x in (28, 56, 84, 112):
            cv.circle(self.rgb, (x, 50), 12, (175, 198, 207), -1, cv.LINE_AA)

    def test_requires_both_pixels_and_matching_anchors(self):
        for rows in [
            self.rows[:1],
            [self.rows[0], ({"role": "bowl"}, *self.rows[1][1:])],
        ]:
            self.assertIs(ring_neighbors.refine(rows, self.size, self.rgb), rows)
        blank = np.full_like(self.rgb, 130)
        self.assertIs(ring_neighbors.refine(self.rows, self.size, blank), self.rows)

    def test_one_step_only_and_consistent_across_scale(self):
        for factor in (1, 4):
            rows = [(p, q * factor, t) for p, q, t in self.rows]
            out = ring_neighbors.refine(rows, self.size * factor, self.rgb, trace=True)
            self.assertEqual(len(out), 3)
            measured = [q.mean(0) / factor for _, q, t in out if isinstance(t, dict)]
            np.testing.assert_allclose(measured, [[84, 50]], atol=1)
            self.assertEqual(len(rows), 2)

    def test_stripes_have_inconsistent_radial_support(self):
        stripes = (np.indices(self.rgb.shape[:2])[1] // 4 % 2).astype("f") * 180
        radial, agreement = ring_neighbors.support(
            stripes, np.array([80, 50]), np.array([12, 12])
        )
        self.assertTrue(radial < 0.65 or agreement < 0.4)
