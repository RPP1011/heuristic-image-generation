"""Synthetic tests for individual fruit in attached hanging bunches."""

import unittest

import numpy as np

from .bunch_shape import propose


def bunch(w=8, drift=0.08, angle=0.2, n=3, shift=0):
    y, x = np.indices((120, 160))
    t = (y - 60) / w
    g = np.full((120, 160), 65.0)
    for k in range(n):
        z = (
            (x - 80 - shift) / w
            - (k - 1)
            - ((k - 1) * angle + drift) * t
            - 0.11 * (t * t - 0.20)
        )
        height = np.maximum(0, 1 - abs(t / 2.85) ** 4)
        profile = np.maximum(0, 1 - (z / (0.38 + 0.045 * t)) ** 2)
        h = (
            65
            + (100 + 10 * np.cos(2.15 * t + k)) * np.minimum(1, 2.5 * height) * profile
        )
        g = np.maximum(g, h)
    return g.astype("u1")


class BunchTest(unittest.TestCase):
    def test_three_ridges_remain_separate(self):
        for w in (8, 9):
            for shift in (-14, 0, 16):
                g = bunch(w, 0.03, 0.15, shift=shift)
                result = list(propose(g))
                self.assertEqual(len(result), 3)
                centers = []
                for score, family in result:
                    self.assertTrue(0 < score <= 1)
                    self.assertEqual(len(family), 1)
                    name, q = family[0]
                    self.assertEqual(name, "banana")
                    self.assertLessEqual(len(q), 12)
                    self.assertTrue(np.all(q >= 0))
                    self.assertTrue(np.all(q <= (160, 120)))
                    centers.append(q[:, 0].mean())
                self.assertTrue(np.all(np.diff(sorted(centers)) > 0.65 * w))

    def test_missing_lobes(self):
        for n in (1, 2):
            self.assertEqual(list(propose(bunch(9, 0.03, 0.15, n=n))), [])

    def test_uniform_and_parallel(self):
        _y, x = np.indices((120, 160))
        for g in (
            np.full((120, 160), 100, "u1"),
            np.where(x % 8 < 4, 35, 165).astype("u1"),
        ):
            self.assertEqual(list(propose(g)), [])
