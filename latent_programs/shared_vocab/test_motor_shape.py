"""Exercise the axle search with translated cars and missing parts."""

import unittest

import cv2 as cv
import numpy as np

from .motor_shape import propose


def vehicle():
    g = np.full((120, 160), 185, "u1")
    g[64:] = 139
    cv.ellipse(g, (80, 91), (48, 4), 0, 0, 360, 42, -1)
    cv.fillConvexPoly(
        g,
        np.array(
            [
                [32, 86],
                [32, 73],
                [51, 68],
                [65, 58],
                [91, 57],
                [111, 68],
                [126, 71],
                [128, 86],
            ]
        ),
        97,
    )
    for a, b in [(57, 76), (80, 102)]:
        cv.rectangle(g, (a, 62), (b, 72), 38, -1)
    cv.line(g, (32, 78), (127, 78), 116, 2)
    cv.line(g, (36, 88), (125, 88), 30, 4)
    for x in (51, 109):
        cv.circle(g, (x, 85), 8, 21, -1)
        cv.circle(g, (x, 85), 4, 172, -1)
    return g


class MotorTest(unittest.TestCase):
    def test_axle_and_body_translate(self):
        g = vehicle()
        for shift in (-15, 0, 15):
            found = list(propose(np.roll(g, shift, axis=1)))
            self.assertEqual(len(found), 1)
            score, family = found[0]
            self.assertGreater(score, 0)
            self.assertEqual([r for r, _ in family], ["car", "wheel", "wheel"])
            for (_, poly), u in zip(family[1:], (51, 109), strict=True):
                np.testing.assert_allclose(
                    poly.mean(0), [u + shift + 0.5, 85.5], atol=1.5
                )
            for _, poly in family:
                self.assertTrue(3 <= len(poly) <= 12)
                self.assertTrue(np.all(poly >= 0) and np.all(poly <= g.shape[::-1]))

    def test_needs_both_wheels(self):
        for u in (51, 109):
            g = vehicle()
            cv.circle(g, (u, 85), 9, 26, -1)
            self.assertFalse(list(propose(g)))

    def test_needs_glass_and_ground(self):
        for region, value in ((np.s_[:75], 97), (np.s_[94:], 20)):
            g = vehicle()
            g[region] = value
            self.assertFalse(list(propose(g)))
