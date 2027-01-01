"""Check the junction geometry on line drawings with no recognizable objects."""

import unittest

import cv2 as cv
import numpy as np

from . import floor_shape


def _draw(lines):
    gray = np.full((120, 160), 128, "u1")
    for x, y, u, v in lines:
        cv.line(gray, (x, y), (u, v), 220, 2, cv.LINE_AA)
    return gray


def _front(level=74, side=True, clutter=False):
    lines = [(x, 14, x, level) for x in [21, 53, 87, 123]]
    lines.extend([(20, 14, 124, 14), (20, 30, 124, 30), (20, level, 124, level)])
    if side:
        lines.append((123, level, 143, 119))
    if clutter:
        lines.append((79, level + 3, 79, 117))
    return _draw(lines)


def _corner(level=69, up=True):
    lines = [
        (10, 6, 10, level),
        (146, 6, 146, level),
        (10, 13, 146, 13),
        (80, level, 12, level + 24),
        (80, level, 145, level + 26),
    ]
    if up:
        lines.append((80, 5, 80, level))
    return _draw(lines)


class FloorShapeTest(unittest.TestCase):
    def patch(self, gray):
        [(_, [(role, poly)])] = list(floor_shape.propose(gray))
        self.assertEqual(role, "floor")
        self.assertTrue(cv.isContourConvex(poly.astype("f")))
        self.assertTrue(np.all((poly >= 0) & (poly <= gray.shape[::-1])))
        self.assertEqual(poly[:, 1].max(), gray.shape[0])
        return poly

    def test_moving_base_moves_patch(self):
        for level in (74, 85):
            poly = self.patch(_front(level))
            self.assertAlmostEqual(poly[:, 1].min(), level, delta=3)
            self.assertGreater(poly[2, 0], poly[1, 0] + 15)

    def test_corner_meets_upright(self):
        for level in (69, 84):
            poly = self.patch(_corner(level))
            x, y = poly[np.argmin(poly[:, 1])]
            self.assertAlmostEqual(x, 80, delta=3)
            self.assertAlmostEqual(y, level, delta=3)

    def test_geometry_survives_contrast_inversion(self):
        for gray in (_front(), _corner()):
            np.testing.assert_allclose(self.patch(gray), self.patch(255 - gray), atol=2)

    def test_reflection_reverses_side(self):
        poly = self.patch(_front()[:, ::-1].copy())
        self.assertLess(poly[-1, 0], poly[0, 0] - 15)

    def test_abstains_without_junctions_or_space(self):
        for gray in (
            _front(side=False),
            _front(clutter=True),
            _corner(up=False),
            _draw([(0, 80, 159, 80)]),
            _draw([]),
        ):
            self.assertFalse(list(floor_shape.propose(gray)))
