"""Changing the supports, curvature and hue of an otherwise fixed canopy."""

import unittest

import cv2 as cv
import numpy as np

from .awning_shape import detect


def scene(count=1, rise=14, post=False, gable=False, color=(240, 32, 48)):
    rgb = np.full((120, 160, 3), 132, "u1")
    for k in range(count):
        x = 17 + k * 52
        t = np.linspace(-1, 1, 52)
        curve = rise * (1 - np.sqrt(1 - 0.85 * t * t)) / 0.62
        if gable:
            curve = rise * np.abs(t)
        for j, z in enumerate(curve):
            rgb[30 + round(z) : 49, x + j] = color
        if post:
            rgb[49:88, x + 25 : x + 27] = 40
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), rgb


class TestAwning(unittest.TestCase):
    def test_single_needs_both_support_and_arch(self):
        self.assertFalse(detect(*scene()))
        self.assertFalse(detect(*scene(post=True, rise=0)))
        found = detect(*scene(post=True))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][1][0][0], "umbrella")

    def test_touching_arches_have_separate_bounds(self):
        for color in [(240, 34, 28), (20, 188, 235), (32, 240, 36)]:
            for rise in (8, 10, 12, 14):
                gray, rgb = scene(count=2, rise=rise, color=color)
                for a, b in [(gray, rgb), (cv.flip(gray, 1), cv.flip(rgb, 1))]:
                    with self.subTest(color=color, rise=rise):
                        result = detect(a, b)
                        self.assertEqual(len(result), 2)
                        left, right = sorted(
                            [z[1][0][1] for z in result], key=lambda q: q[0, 0]
                        )
                        self.assertLess(left[:, 0].max(), right[:, 0].min())
                        for outline in (left, right):
                            self.assertLessEqual(len(outline), 12)
                            self.assertGreater(np.ptp(outline[:, 0]), 0.29)
                            self.assertTrue(((outline >= 0) & (outline <= 1)).all())

    def test_two_gables_are_not_canopies(self):
        for rise in (8, 10, 12, 14):
            self.assertFalse(detect(*scene(count=2, rise=rise, gable=True)))

    def test_absent_chromatic_evidence(self):
        gray, rgb = scene(count=2, post=True)
        self.assertFalse(detect(gray))
        self.assertFalse(detect(gray, cv.cvtColor(gray, cv.COLOR_GRAY2RGB)))
        self.assertFalse(detect(gray[:10], rgb[:10]))
