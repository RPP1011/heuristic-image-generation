"""Counterfactual checks for chairs at the foreground frame edge."""

import unittest

import cv2 as cv
import numpy as np

from .seat_profile import propose


def fan(rail=True, drift=0.08, n=6, width=14, start=54):
    g = np.full((120, 160), 208, "u1")

    def point(u, y):
        return (round(80 + u * (width - drift * (y - start))), y)

    if rail:
        cv.rectangle(g, (18, start - 19), (142, start), 31, -1)
    for c in np.arange(n) - (n - 1) * 0.5:
        q = np.array(
            [
                point(c - 0.18, start),
                point(c + 0.18, start),
                point(c + 0.18, 120),
                point(c - 0.18, 120),
            ]
        )
        cv.fillConvexPoly(g, q, 31)
    return cv.GaussianBlur(g, (3, 3), 0.6)


class SeatProfile(unittest.TestCase):
    def test_visible_spindles(self):
        for width, start in [(12, 54), (16, 54), (16, 3)]:
            g = fan(width=width, start=start)
            for image in (g, 255 - g, g[:, ::-1]):
                with self.subTest(width=width, start=start):
                    [(score, parts)] = propose(image)
                    self.assertGreater(score, 0)
                    self.assertEqual(
                        [role for role, _ in parts], ["chair"] + 6 * ["chair_slat"]
                    )
                    for _, q in parts:
                        self.assertLessEqual(len(q), 12)
                        self.assertGreater(cv.contourArea(q.astype("f")), 0)
                        self.assertTrue((q >= 0).all())
                        self.assertTrue((q <= g.shape[::-1]).all())
                    # The rods converge but do not bridge the gaps.
                    rods = np.array([q for _, q in parts[1:]])
                    upper = rods[:, :2, 0].mean(1)
                    lower = rods[:, 2:, 0].mean(1)
                    self.assertGreater(np.ptp(upper), np.ptp(lower))
                    self.assertTrue((rods[:-1, 2, 0] < rods[1:, 3, 0]).all())

    def test_unconnected_streaks(self):
        self.assertFalse(list(propose(fan(rail=False))))

    def test_parallel_blinds(self):
        self.assertFalse(list(propose(fan(drift=0))))

    def test_missing_spindles(self):
        self.assertFalse(list(propose(fan(n=3))))

    def test_undersized_input(self):
        self.assertFalse(list(propose(np.ones((160, 11), "u1"))))
