"""Structural checks for both free knives and upright silhouettes."""

import unittest

import cv2 as cv
import numpy as np

from . import blade_shape


def block(xs=(26, 35, 52)):
    g = np.full((110, 160), 180, "u1")
    for j, x in enumerate(xs):
        top = 20 + j
        q = np.array(
            [
                [x - 2, top],
                [x + 2, top],
                [x + 2, top + 20],
                [x, top + 35],
                [x - 2, top + 28],
            ]
        )
        cv.fillConvexPoly(g, q, 20)
    return g


def knife(pin=True, edge=True, offset=0):
    g = np.full((110, 160), 182, "u1")
    if edge:
        cv.fillConvexPoly(g, np.array([[30, 53], [83, 50], [83, 60], [50, 59]]), 93)
    cv.rectangle(g, (83, 50), (117, 60), 19, -1)
    if pin:
        for i, x in enumerate((90, 100, 110)):
            g[55 + (offset if i == 1 else 0), x] = 229
    return g


class BladeShapeTest(unittest.TestCase):
    def test_individual_silhouettes(self):
        g = block()
        for im, xs in [(g, [26, 35, 52]), (g[:, ::-1].copy(), [108, 125, 134])]:
            fits = list(blade_shape.propose(im))
            self.assertEqual(len(fits), 3)
            centers = []
            for score, parts in fits:
                self.assertTrue(0 < score <= 1)
                [(role, q)] = parts
                self.assertEqual(role, "knife")
                self.assertLessEqual(len(q), 12)
                self.assertGreater(np.ptp(q[:, 1]), 30)
                centers.append(q[:, 0].mean())
            np.testing.assert_allclose(sorted(centers), xs, atol=2)

    def test_regular_grill_or_two_bars(self):
        for img in [block((20, 32, 44, 56)), block((26, 35))]:
            self.assertFalse(list(blade_shape.propose(img)))

    def test_grip_and_blade_have_independent_extents(self):
        g = knife()
        for im in [g, g[:, ::-1].copy(), g.T.copy()]:
            [(_, parts)] = list(blade_shape.propose(im))
            self.assertEqual([role for role, _ in parts], ["knife", "utensil_handle"])
            blade, grip = [q for _, q in parts]
            axis = np.ptp(blade, axis=0).argmax()
            self.assertGreater(np.ptp(blade[:, axis]), 41)
            self.assertLess(np.ptp(grip[:, axis]), 40)
            self.assertGreater(np.linalg.norm(blade.mean(0) - grip.mean(0)), 30)

    def test_need_rivet_alignment_and_edge_continuation(self):
        for img in [knife(False), knife(edge=False), knife(offset=3)]:
            self.assertFalse(list(blade_shape.propose(img)))

    def test_no_supported_geometry(self):
        for size in [(8, 160), (110, 160)]:
            self.assertFalse(list(blade_shape.propose(np.full(size, 85, "u1"))))
