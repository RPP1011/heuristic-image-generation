"""Structural controls for repeating slats, their extent and common endpoints."""

import unittest

import numpy as np

from .blinds_shape import propose


def field(slope=0.08, spacing=5.4, warp=0, background=False):
    y, x = np.indices((110, 160))
    plane = y - (x - 80) * slope
    phase = plane / spacing + warp * np.sin(x / 10)
    pattern = 100 + 55 * np.sin(phase * 2 * np.pi)
    bounds = (x > 25) & (x < 136) & (plane > 16) & (plane < 94)
    return np.where(bounds | background, pattern, 180).astype("u1")


class HorizontalSlats(unittest.TestCase):
    def test_extent(self):
        for g in (field(), 255 - field(), field()[:, ::-1]):
            [(confidence, [(name, q)])] = propose(g)
            self.assertEqual(name, "horizontal_slats")
            self.assertTrue(0.8 < confidence <= 1)
            np.testing.assert_allclose(q.min(0), [25, 12], atol=4)
            np.testing.assert_allclose(q.max(0), [135, 98], atol=4)

    def test_unbounded_stripes(self):
        self.assertFalse(list(propose(field(slope=0, background=True))))

    def test_wavy_fabric(self):
        self.assertFalse(list(propose(field(slope=0, warp=0.23))))

    def test_brick_courses(self):
        y, x = np.indices((110, 160))
        mortar = (y % 6 == 0) | ((x + 6 * (y // 6 % 2)) % 12 == 0)
        wall = np.where((x > 24) & (x < 135) & mortar, 55, 180)
        self.assertFalse(list(propose(wall.astype("u1"))))

    def test_few_rails(self):
        g = np.full((110, 160), 138, "u1")
        g[10:90:16, 25:136] = 210
        self.assertFalse(list(propose(g)))
