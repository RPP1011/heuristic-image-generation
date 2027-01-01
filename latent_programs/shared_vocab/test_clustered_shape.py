"""Tests for radially alternating projected panels."""

import unittest

import cv2 as cv
import numpy as np

from .clustered_shape import RULE, alternating, detect, theta


def pair(plain=False):
    rgb = np.full((116, 160, 3), 109, "u1")
    yy, xx = np.indices(rgb.shape[:2])
    for j, (cx, cy) in enumerate([(41, 52), (112, 59)]):
        x = (xx - cx) / 25
        y = (yy - cy) / 25
        d = 0.24
        b = 0.57
        active = x * x + ((y - d) / b) ** 2 <= 1
        angle = np.arctan2(y, x)
        phase = np.cos(angle * 4)
        if plain:
            phase = np.cos(x * 14)
        bright = active & (phase >= 0)
        rgb[active] = [17, 34, 110]
        rgb[bright] = [250, 236, 108] if j else [240, 241, 244]
    return rgb


def scan(rgb):
    return detect(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), rgb)


class FanTest(unittest.TestCase):
    def test_multiple_hubs(self):
        for image in (pair(), cv.flip(pair(), 1)):
            results = scan(image)
            self.assertEqual(len(results), 2)
            for score, parts, rule, details in results:
                self.assertEqual(rule, RULE)
                self.assertGreater(score, 0)
                ((name, q),) = parts
                self.assertEqual(name, "umbrella")
                self.assertEqual(q.shape, (12, 2))
                self.assertTrue(np.all((q >= 0) & (q <= 1)))
                self.assertAlmostEqual(details["angular_fit"], score, places=3)

    def test_all_four_dark_lobes_required(self):
        profile = 120 + 70 * np.cos(4 * theta)
        self.assertTrue(alternating(profile, 70))
        profile[4:9] = 175
        self.assertFalse(alternating(profile, 70))

    def test_parallel_stripes(self):
        self.assertFalse(scan(pair(True)))

    def test_blank(self):
        self.assertFalse(scan(np.full((112, 160, 3), 162, "u1")))
