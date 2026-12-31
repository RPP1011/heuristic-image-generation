import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("trimesh") and importlib.util.find_spec("skimage"):
    from .mesh import LEVEL, skin
from .ray_solid import blurred, field
from .rotate_data import shell


def block(size, origin):
    cells = np.argwhere(np.ones(size, bool)) + origin
    return shell((cells + 0.5) / 16 - 1)


@unittest.skipUnless("skin" in globals(), "install assembly/mesh_requirements.txt")
class RaySolidTests(unittest.TestCase):
    def test_recover_interior_and_world_order(self):
        cube = block((12, 12, 12), [3, 8, 18])
        result = field(cube, 3)
        self.assertEqual(result.shape, (96, 96, 96))
        self.assertTrue(np.isfinite(result).all())
        center = (26, 41, 71)
        self.assertGreater(result[center], LEVEL)
        self.assertLess(blurred(cube, 3)[center], LEVEL)
        self.assertLess(result[center[::-1]], LEVEL)
        mesh = skin(result, np.zeros(3), 3)
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(mesh.body_count, 1)
        self.assertAlmostEqual(mesh.volume, (12 / 16) ** 3, delta=0.06)

    def test_two_parallel_sheets_do_not_imply_full_volume(self):
        front = block((10, 10, 1), [11, 11, 6])
        back = block((10, 10, 1), [11, 11, 25])
        obs = np.vstack((front, back))
        grid = field(obs, 3)
        self.assertGreater(grid[46, 46, 19], LEVEL)
        self.assertGreater(grid[46, 46, 76], LEVEL)
        self.assertLess(grid[46, 46, 46], LEVEL)
        self.assertEqual(skin(grid, np.zeros(3), 3).body_count, 2)

    def test_duplicate_order_and_even_subdivision(self):
        obs = block((1, 1, 1), [6, 10, 7])
        grid = field(obs, 2)
        self.assertGreater(grid.max(), LEVEL)
        np.testing.assert_array_equal(grid, field(np.vstack([obs, obs]), 2))
        more = block((7, 4, 1), [7, 3, 4])
        np.testing.assert_array_equal(field(more, 2), field(more[::-1], 2))

    def test_bad_input(self):
        for obs in (np.empty((0, 3)), [1, 2, 3], [[np.nan, 0, 0]]):
            with self.assertRaises(ValueError):
                field(obs, 3)
        with self.assertRaises(ValueError):
            field([[0, 0, 0]], 0)
