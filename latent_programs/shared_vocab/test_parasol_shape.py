"""Geometric controls for face-on parasols and canopies on stands."""

import unittest

import cv2 as cv
import numpy as np

from .parasol_shape import propose


def panels(radius=40, sectors=8):
    y, x = np.mgrid[-79.5:80, -79.5:80]
    mask = np.hypot(x, y) <= radius
    f = np.where(np.sin(np.arctan2(y, x) * (sectors / 2) + 0.3) > 0, 240, 23)
    return np.where(mask, f, 125).astype("u1")


def lamp(d=34, tilt=0.2, shaft=True):
    phi = np.arange(8) * np.pi / 4 + tilt
    g = np.full((130, 160), 180, "u1")
    canopy = np.stack(
        [75 + 0.5 * d * np.cos(phi), 60 + 0.41 * d * (np.sin(phi) - 1)], 1
    )
    cv.fillPoly(g, [np.rint(canopy).astype("i4")], 25)
    if shaft:
        cv.line(g, (75, 60), (75, 60 + d), 33, 1)
    return g


class TestParasol(unittest.TestCase):
    def test_fan(self):
        for r, n in [(30, 8), (45, 10), (50, 12)]:
            gray = panels(r, n)
            for g in (gray, gray[:, ::-1].copy(), cv.GaussianBlur(gray, (3, 3), 0.65)):
                found = list(propose(g))
                self.assertEqual(len(found), 1)
                score, family = found[0]
                self.assertGreater(score, 0)
                role, poly = family[0]
                self.assertEqual(role, "umbrella")
                self.assertLessEqual(len(poly), 12)
                self.assertLess(np.linalg.norm(poly.mean(0) - 80), 5)
                self.assertAlmostEqual(np.ptp(poly[:, 0]), 2 * r, delta=10)

    def test_on_stand(self):
        for d in [24, 32, 40]:
            found = list(propose(lamp(d, 0)))
            self.assertEqual(len(found), 1)
            _, family = found[0]
            self.assertEqual(
                [role for role, _ in family], ["umbrella", "umbrella_shaft"]
            )
            mast = family[1][1]
            self.assertAlmostEqual(mast[:, 0].mean(), 75, delta=2)
            self.assertAlmostEqual(np.ptp(mast[:, 1]), d, delta=4)

    def test_no_support_or_ribs(self):
        self.assertEqual(list(propose(lamp(32, 0, False))), [])
        self.assertEqual(list(propose(panels(35, 4))), [])
        self.assertEqual(list(propose(np.zeros((20, 160), "u1"))), [])
        self.assertEqual(list(propose(np.zeros((160, 8), "u1"))), [])

    def test_octagon_on_broad_signpost(self):
        gray = lamp(32, 0, False)
        cv.line(gray, (75, 60), (75, 94), 33, 2)
        self.assertEqual(list(propose(gray)), [])
        self.assertEqual(list(propose(cv.GaussianBlur(gray, (3, 3), 0.65))), [])

    def test_do_not_extrapolate_rim_beyond_frame(self):
        gray = lamp(32, 0)
        self.assertEqual(list(propose(gray[:, 59:])), [])
