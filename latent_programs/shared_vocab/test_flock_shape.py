"""Geometric controls for the side-on flank and support search."""

import unittest

import cv2 as cv
import numpy as np

from .flock_shape import propose


def _scene(x=80, width=52, legs=(0.15, 0.85), contrast=165):
    yy, xx = np.indices((100, 160))
    u, v = (xx - x) / width, (yy - 18) / width
    gray = np.full(xx.shape, 105, "u1")
    for leg in legs:
        gray[(abs(u + 0.5 - leg) < 0.037) & (v > 0.42) & (v < 0.85)] = 38
    flank = (abs(u) <= 0.5) & (v >= 0.16 * (2 * u) ** 8) & (v < 0.53)
    gray[flank] = np.clip(
        235 - contrast * v[flank] / 0.53 + 60 * (2 * u[flank]) ** 4, 0, 255
    )
    return cv.GaussianBlur(gray, (3, 3), 0.5)


class FlockShapeTest(unittest.TestCase):
    def test_scale_location_and_supports(self):
        for width in (28, 44, 52, 72):
            frame = _scene(width=width)
            with self.subTest(width=width):
                [(score, parts)] = propose(frame)
                self.assertTrue(0 < score <= 1)
                self.assertEqual(
                    [role for role, _ in parts], ["sheep", "sheep_leg", "sheep_leg"]
                )
                body, left, right = [p for _, p in parts]
                self.assertAlmostEqual(np.ptp(body[:, 0]), width, delta=3)
                for poly in (body, left, right):
                    self.assertTrue(3 <= len(poly) <= 12)
                    self.assertTrue((poly >= 0).all())
                    self.assertTrue((poly <= frame.shape[::-1]).all())
                for leg, offset in [(left, -0.35), (right, 0.35)]:
                    self.assertAlmostEqual(
                        leg[:, 0].mean(), 80 + offset * width, delta=3
                    )
                    self.assertLess(leg[:, 1].min(), body[:, 1].max())
                    self.assertGreater(leg[:, 1].max(), body[:, 1].max() + width * 0.1)

    def test_two_separate_flanks(self):
        frame = _scene(35, 40)
        frame[:, 80:] = _scene(118, 52)[:, 80:]
        for g in (frame, np.fliplr(frame)):
            fits = list(propose(g))
            self.assertEqual(len(fits), 2)
            centers = sorted(parts[0][1][:, 0].mean() for _, parts in fits)
            self.assertGreater(centers[1] - centers[0], 75)

    def test_requires_supports_and_shading(self):
        for legs in ((), (0.15,), (0.85,), (0.15, 0.50, 0.85), (0.42, 0.58)):
            with self.subTest(legs=legs):
                self.assertFalse(list(propose(_scene(legs=legs))))
        self.assertFalse(list(propose(_scene(contrast=0))))
        self.assertFalse(list(propose(np.zeros((100, 160), "u1"))))
