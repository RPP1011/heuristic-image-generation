"""A projected opening requires its surrounding physical structure."""

import unittest

import cv2 as cv
import numpy as np

from .basin_shape import Oval, frontal, propose, verify


def seat(lid=True, hole=True):
    g = np.full((155, 140), 80, "u1")
    if lid:
        cv.ellipse(g, (70, 46), (25, 30), 0, 0, 360, 192, -1)
    cv.ellipse(g, (70, 95), (28, 16), 0, 0, 360, 210, -1)
    if hole:
        cv.ellipse(g, (70, 95), (18, 10), 0, 0, 360, 32, -1)
    return g


def pan(drain):
    g = np.full((120, 160), 90, "u1")
    cv.ellipse(g, (85, 65), (31, 26), 0, 0, 360, 185, -1)
    if drain is not None:
        cv.ellipse(g, (85 + drain, 65), (6, 4), 0, 0, 360, 60, -1)
    return g


class BasinTest(unittest.TestCase):
    def test_raised_lid_and_annulus(self):
        for g in [seat(), seat()[:, ::-1], seat() - 20]:
            rows = list(propose(g))
            self.assertEqual(len(rows), 1)
            _, parts = rows[0]
            self.assertEqual(
                [s for s, q in parts],
                ["toilet", "toilet_lid", "toilet_rim", "toilet_opening"],
            )
            for _, q in parts:
                self.assertLessEqual(len(q), 12)
                self.assertTrue(np.all((q >= 0) & (q < g.shape[1::-1])))
        self.assertFalse(list(propose(seat(lid=False))))
        self.assertFalse(list(propose(seat(hole=False))))

    def test_nested_drain(self):
        self.assertFalse(list(propose(pan(None))))
        self.assertFalse(list(propose(pan(23))))
        _, parts = next(propose(pan(0)))
        self.assertEqual([s for s, q in parts], ["toilet", "toilet_drain"])
        np.testing.assert_allclose(parts[1][1].mean(0), [85, 65], atol=1)

    def test_front_view_requires_aligned_foot(self):
        def ellipse(x, y, w, h, t):
            return Oval(x, y, w, h, 0, t, False, 1, 1, w, h)

        surfaces = [
            ellipse(55, 74, 40, 80, 130),
            ellipse(55, 54, 35, 40, 190),
            ellipse(55, 89, 21, 20, 190),
        ]
        self.assertFalse(list(frontal(surfaces)))
        self.assertFalse(list(frontal(surfaces + [ellipse(90, 124, 16, 22, 145)])))
        _, parts = next(frontal(surfaces + [ellipse(55, 124, 16, 22, 145)]))
        self.assertEqual(
            [s for s, q in parts],
            ["toilet", "toilet_lid", "toilet_opening", "toilet_base"],
        )

    def test_drain_verification_requires_nested_pan(self):
        flat = pan(0)
        _, parts = next(propose(flat))
        self.assertFalse(verify(flat, parts))
        bowl = flat.copy()
        cv.ellipse(bowl, (85, 65), (19, 16), 0, 0, 360, 144, -1)
        cv.ellipse(bowl, (85, 65), (6, 4), 0, 0, 360, 60, -1)
        self.assertTrue(verify(bowl, parts))
        split = bowl.copy()
        split[:, 85:] -= 56
        self.assertFalse(verify(split, parts))
        _, hinged = next(propose(seat()))
        self.assertTrue(verify(seat(), hinged))
