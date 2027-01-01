"""Check whether a uniform rectangle is a backdrop or the margin of a photo."""

import unittest

import numpy as np

from .images import framed_scene


class MarginTest(unittest.TestCase):
    def test_distributed_edges_and_corners(self):
        grid = np.indices((144, 192)) // 8
        inside = np.zeros((144, 192), bool)
        inside[6:-6, 6:-6] = True
        rgb = np.zeros((144, 192, 3), "u1")
        rgb[inside] = 160
        self.assertFalse(framed_scene(rgb, inside))
        rgb[inside & (grid[0] % 2 == grid[1] % 2)] = 60
        self.assertTrue(framed_scene(rgb, inside))
        missing = inside.copy()
        missing[-30:, :30] = missing[-30:, -30:] = False
        self.assertFalse(framed_scene(rgb, missing))
        small = inside.copy()
        small[:44] = False
        self.assertFalse(framed_scene(rgb, small))
