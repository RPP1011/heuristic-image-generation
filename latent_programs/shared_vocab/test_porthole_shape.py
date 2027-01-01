"""Disambiguate repeated dark dots from cabin windows."""

import unittest

import cv2 as cv
import numpy as np

from . import porthole_shape as ps


def profile(fin=True):
    g = np.full((106, 160), 110, "u1")
    cv.rectangle(g, (21, 49), (141, 63), 225, -1)
    if fin:
        cv.fillConvexPoly(g, np.int32([[21, 51], [14, 22], [21, 22], [50, 51]]), 130)
    for x in range(61, 101, 5):
        g[55:58, x : x + 2] = 50
    return g


class TestPorthole(unittest.TestCase):
    def test_parallel_windows_require_fin(self):
        g = profile(False)
        self.assertTrue(any(len(row) >= 5 for row in ps._rows(ps._tiny(g))))
        self.assertFalse(ps.detect(g))

    def test_cabin(self):
        g = profile()
        [(_score, parts, _rule, _extras)] = ps.detect(g)
        self.assertEqual(parts[0][0], "airplane")
        self.assertEqual(len(parts) - 1, 8)
        for role, q in parts[1:]:
            self.assertEqual(role, "cabin_window")
            self.assertTrue(np.all((q >= 0) & (q <= 1)))

    def test_converging_apertures_alone(self):
        g = np.full((120, 160), 171, "u1")
        for j in range(7):
            d = 72 / (1 + 0.36 * j)
            x, y = round(86 - d), round(40 + 0.38 * d)
            cv.ellipse(
                g,
                (x, y),
                (max(1, round(0.001 * d * d)), round(0.22 * d)),
                0,
                0,
                360,
                28,
                -1,
            )
        self.assertTrue(any(len(row) >= 4 for row in ps._rows(ps._openings(g))))
        self.assertFalse(ps.detect(g))
