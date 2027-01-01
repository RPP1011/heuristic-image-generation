"""Exercise annulus evidence and independent support without data files."""

import unittest

import cv2 as cv
import numpy as np

from .ring_shape import propose


def rings(centers, radius=16):
    y, x = np.indices((104, 160))
    distance = (
        np.minimum.reduce([np.hypot(x - cx, y - cy) for cx, cy in centers]) / radius
    )
    intensity = np.interp(
        distance, [0, 0.2, 0.45, 0.66, 0.83, 1, 1.2], [23, 24, 138, 151, 136, 42, 32]
    )
    return intensity.astype("u1")


class RingTest(unittest.TestCase):
    def test_separate_open_rings(self):
        for r in (9, 12, 16, 21, 28):
            for dx, dy in [(2 * r, 0), (0, 2 * r), (round(1.6 * r), round(1.2 * r))]:
                centers = [(43, 37), (43 + dx, 37 + dy)]
                if centers[1][1] + r >= 104:
                    continue
                out = list(propose(rings(centers, r)))
                self.assertEqual(len(out), 2)
                roots = set()
                for score, family in out:
                    self.assertTrue(0 < score <= 1)
                    self.assertEqual(len(family), 1)
                    label, q = family[0]
                    self.assertEqual(label, "donut")
                    self.assertLessEqual(len(q), 12)
                    self.assertTrue(np.all(q >= 0))
                    self.assertTrue(np.all(q <= (160, 104)))
                    c = min(centers, key=lambda pt: np.linalg.norm(q.mean(0) - pt))
                    roots.add(c)
                    self.assertLess(cv.pointPolygonTest(q.astype("f"), c, False), 0)
                    self.assertGreater(cv.contourArea(q.astype("f")), r * r * 2)
                self.assertEqual(roots, set(centers))

    def test_no_holes_without_separate_outer_edges(self):
        # A single smooth face with two dark sockets.
        y, x = np.indices((104, 160))
        d = np.minimum(np.hypot(x - 54, y - 52), np.hypot(x - 86, y - 52))
        values = np.interp(d, [0, 3, 7, 10], [18, 25, 140, 161])
        self.assertEqual(list(propose(values.astype("u1"))), [])

    def test_missing_member_is_not_inferred(self):
        pair = [(35, 52), (69, 52)]
        out = list(propose(rings(pair)))
        self.assertEqual(len(out), 2)
        self.assertEqual(list(propose(rings(pair[:1]))), [])
        self.assertEqual(list(propose(rings([(35, 52), (103, 52)]))), [])
        self.assertEqual(list(propose(np.full((104, 160), 127, "u1"))), [])

    def test_occluded_neighbor_does_not_cover_foreground(self):
        pair = rings([(45, 50), (80, 50)])
        back = rings([(22, 56)], 12)
        out = list(propose(np.where(pair <= 32, back, pair)))
        self.assertEqual(len(out), 3)
        # The source spans use the last polygon at a pixel. Earlier roots
        # must be drawn behind the pair defining the foreground.
        self.assertLess(out[0][1][0][1][:, 0].mean(), 30)
        self.assertGreater(min(f[0][1][:, 0].mean() for _, f in out[1:]), 35)

    def test_flip_and_gain(self):
        g = rings([(46, 45), (80, 52)])
        for sample in (
            g,
            g[:, ::-1].copy(),
            (g * 1.1).astype("u1"),
            cv.GaussianBlur(g, (3, 3), 0.65),
        ):
            self.assertEqual(len(list(propose(sample))), 2)
