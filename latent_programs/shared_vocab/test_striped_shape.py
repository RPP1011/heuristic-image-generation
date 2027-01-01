"""Controlled interventions on stripe geometry, attachment and contrast."""

import unittest

import cv2 as cv
import numpy as np

from .striped_shape import lattice, propose


def flank(pattern="curved", supports=True):
    y, x = np.mgrid[:120, :160]
    gray = np.full_like(x, 145, "u1")
    if supports:
        for foot in [44, 64, 92, 112]:
            cv.line(gray, (foot, 54), (foot, 96), 75, 7)
    body = ((x - 77) / 48) ** 2 + ((y - 42) / 20) ** 2 < 1
    phase = x + 0.045 * (y - 42) ** 2 * np.cos((x - 55) / 20)
    if pattern == "straight":
        phase = x
    elif pattern == "rings":
        phase = np.hypot(x - 77, y - 42)
    elif pattern == "wallpaper":
        body[:] = True
    gray[body] = (128 + 94 * np.sin(phase[body] * 2 * np.pi / 6)).astype("u1")
    return gray


class ZebraTest(unittest.TestCase):
    def test_curved_stripes_on_supported_body(self):
        g = flank()
        for image in (g, g[:, ::-1], 255 - g):
            ((score, parts),) = list(propose(image))
            self.assertGreater(score, 0)
            self.assertEqual(parts[0][0], "zebra")
            self.assertGreaterEqual(len(parts), 3)
            for role, q in parts:
                self.assertTrue(3 <= len(q) <= 12)
                self.assertTrue(((q >= 0) & (q <= image.shape[::-1])).all())
                if role == "zebra_leg":
                    self.assertGreater(q[:, 1].max(), 85)

    def test_turning_stripes_alone_are_insufficient(self):
        self.assertEqual(list(propose(flank(supports=False))), [])
        self.assertEqual(list(propose(flank("wallpaper"))), [])

    def test_regular_patterns_with_uprights(self):
        for pattern in ("straight", "rings"):
            self.assertEqual(list(propose(flank(pattern))), [])

    def test_orthogonal_grid_can_turn_without_bending(self):
        for tilt in (0, 17, 55, 111):
            grid = np.deg2rad(2 * (tilt + np.array([0, -2, 4, 93, 90, 89])))
            self.assertTrue(lattice(np.cos(grid), np.sin(grid)))
            turn = np.deg2rad(2 * (tilt + np.arange(-45, 45)))
            self.assertFalse(lattice(np.cos(turn), np.sin(turn)))

    def test_no_edges(self):
        self.assertEqual(list(propose(np.full((98, 160), 120, "u1"))), [])
