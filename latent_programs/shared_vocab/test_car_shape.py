"""Test a translated assembly and selectively remove structural evidence."""

import unittest

import cv2 as cv
import numpy as np

from .car_shape import propose


def vehicle(seed=7):
    rng = np.random.default_rng(seed)
    g = np.full((120, 160), 180, "u1")
    g[:72] = rng.integers(110, 238, (72, 160))
    cv.fillConvexPoly(
        g, np.array([[48, 72], [52, 45], [64, 31], [96, 31], [108, 45], [112, 72]]), 180
    )
    cv.rectangle(g, (50, 47), (110, 72), 32, -1)
    cv.rectangle(g, (53, 50), (107, 65), 215, -1)
    cv.rectangle(g, (60, 34), (100, 44), 80, -1)
    cv.rectangle(g, (65, 34), (67, 44), 230, -1)
    cv.rectangle(g, (83, 34), (85, 44), 165, -1)
    cv.rectangle(g, (52, 64), (108, 70), 110, -1)
    cv.rectangle(g, (56, 53), (104, 59), 20, -1)
    cv.rectangle(g, (53, 50), (58, 65), 42, -1)
    cv.rectangle(g, (102, 50), (107, 65), 42, -1)
    for u in (63, 97):
        cv.rectangle(g, (u - 4, 51), (u + 4, 58), 245, -1)
    cv.rectangle(g, (73, 60), (87, 65), 247, -1)
    cv.rectangle(g, (51, 71), (109, 76), 10, -1)
    return g


class CarTest(unittest.TestCase):
    def test_body_and_aperture_follow_translation(self):
        for seed in (2, 7, 17):
            g = vehicle(seed)
            base = list(propose(g))
            self.assertEqual(len(base), 1)
            _, parts = base[0]
            self.assertEqual([role for role, _ in parts], ["car", "windshield"])
            window = parts[1][1]
            self.assertLess(abs(window[:, 1].mean() - 39), 5)
            for shift in (-27, 26):
                result = list(propose(np.roll(g, shift, axis=1)))
                self.assertEqual(len(result), 1)
                for (_, a), (_, b) in zip(parts, result[0][1], strict=True):
                    np.testing.assert_allclose(a + [shift, 0], b)
                    self.assertTrue(3 <= len(b) <= 12)

    def test_standalone_road_edge_is_insufficient(self):
        for first in (0, 1):
            g = np.full((120, 160), 180, "u1")
            g[50:76, 42:118] = 10
            if first:
                g[:50] = np.random.default_rng(7).integers(0, 240, (50, 160))
            self.assertFalse(list(propose(g)))

    def test_independent_cues(self):
        for name, region, value in (
            ("road", np.s_[77:, :], 12),
            ("cabin", np.s_[30:46, 46:115], 180),
            ("right flank", np.s_[:, 95:], 180),
            ("front details", np.s_[47:68, 53:108], 180),
        ):
            with self.subTest(name=name):
                image = vehicle()
                image[region] = value
                self.assertFalse(list(propose(image)))
