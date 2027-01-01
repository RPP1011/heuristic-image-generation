"""Test candidate geometry without supplying a scene interpretation."""

import unittest

import numpy as np

from . import strip_features as strips


class Strips(unittest.TestCase):
    def test_no_rectangles(self):
        for shape in [(96, 128), (3, 4)]:
            self.assertEqual(strips.candidates(np.full(shape, 140, "u1")), [])

    def test_independent_regions_and_finite_measurements(self):
        image = np.full((96, 128), 140, "u1")
        image[18:38, 10:51] = 24
        image[45:79, 92:102] = 216
        expected = [
            np.array([[10, 18], [51, 18], [51, 38], [10, 38]]),
            np.array([[92, 45], [102, 45], [102, 79], [92, 79]]),
        ]
        proposals = strips.candidates(image)
        for region in expected:
            self.assertLessEqual(min(abs(q - region).max() for q, _ in proposals), 2)
        for q, features in proposals:
            self.assertTrue((q >= 0).all() and (q <= image.shape[::-1]).all())
            self.assertTrue(np.isfinite(list(features.values())).all())
            self.assertTrue({"role", "label", "score", "parent"}.isdisjoint(features))
            self.assertAlmostEqual(
                features["aspect"], features["width"] / features["height"], places=5
            )

    def test_strip_edges_need_support(self):
        g = np.full((60, 80), 100, "u1")
        rects = [(15, 14, 34, 20)]
        self.assertEqual(list(strips._strips(g, rects)), [])
        g[14:34, 57:] = 20
        result = list(strips._strips(g, rects))
        self.assertTrue(any(x == 49 and 7 <= w <= 9 for x, y, w, h in result))
