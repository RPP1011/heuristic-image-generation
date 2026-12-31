"""Synthetic camera and carving checks. No dataset or calibration files."""

import unittest

import numpy as np

from .observe import raster
from .rgb_hull import BACKGROUND, photographs, recover, strict
from .rotate_data import shell


def centers(cells):
    return (np.asarray(cells) + 0.5) / 16 - 1


class HullTest(unittest.TestCase):
    def test_camera_rays_and_dtype(self):
        point = centers([[2, 7, 23]])
        rgb = photographs(point)
        self.assertEqual(rgb.shape, (6, 32, 32, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        pixels = np.argwhere(np.any(rgb != BACKGROUND, axis=3))
        np.testing.assert_array_equal(
            pixels[:, 1:], [[24, 2], [24, 29], [24, 8], [24, 23], [23, 2], [8, 2]]
        )
        np.testing.assert_array_equal(recover(rgb), point)
        rgb[np.any(rgb != BACKGROUND, axis=3)] = [232, 232, 231]
        np.testing.assert_array_equal(strict(rgb), point)

    def test_hull_shell_matches_oracle(self):
        points = np.random.default_rng(732).uniform(-1, 1, (1024, 3))
        cells = raster(points)
        grid = np.zeros((32, 32, 32), bool)
        grid[tuple(cells.T)] = True
        cube = np.indices(grid.shape).reshape(3, -1).T
        valid = np.ones(len(cube), bool)
        for axis in range(3):
            valid &= grid.any(axis=axis)[tuple(np.delete(cube, axis, axis=1).T)]
        target = shell(centers(cube[valid]))
        np.testing.assert_array_equal(recover(photographs(points)), target)

    def test_opposite_occupancies_can_share_all_images(self):
        a = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]])
        b = 1 - a
        rgb = photographs(centers(a))
        np.testing.assert_array_equal(rgb, photographs(centers(b)))
        self.assertEqual(len(recover(rgb)), 8)
        self.assertLess(len(strict(rgb)), 8)

    def test_strict_is_subset_and_preserves_silhouettes(self):
        pts = np.random.default_rng(189).normal(0, 0.34, (1024, 3))
        rgb = photographs(pts)
        hull = recover(rgb)
        small = strict(rgb)
        self.assertLess(len(small), len(hull))
        self.assertTrue(set(map(tuple, small)) <= set(map(tuple, hull)))
        for result in (hull, small):
            np.testing.assert_array_equal(photographs(result), rgb)
        np.testing.assert_array_equal(strict(rgb), small)

    def test_empty_and_invalid(self):
        rgb = photographs(np.empty((0, 3)))
        for method in (recover, strict):
            self.assertEqual(method(rgb).shape, (0, 3))
            with self.assertRaises(ValueError):
                method(rgb[0])
            with self.assertRaises(ValueError):
                method(rgb.astype(float))
