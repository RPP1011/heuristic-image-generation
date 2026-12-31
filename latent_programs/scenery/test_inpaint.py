"""Synthetic grids for exemplar provenance, missing-data independence and seams."""

import unittest

import numpy as np

from scenery.inpaint import fill


class FillTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.grid = rng.integers(0, [32, 32, 32, 256, 16], (29, 40, 5), dtype=np.uint8)

    def check_fill(self, missing):
        original = self.grid.copy()
        before = missing.copy()
        out, donor = fill(self.grid, missing)
        np.testing.assert_array_equal(self.grid, original)
        np.testing.assert_array_equal(missing, before)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.issubdtype(donor.dtype, np.integer))
        self.assertEqual(donor.shape, (*missing.shape, 2))
        self.assertTrue(((donor >= 0) & (donor < missing.shape)).all())
        np.testing.assert_array_equal(donor[~missing], np.argwhere(~missing))
        where = tuple(np.moveaxis(donor, -1, 0))
        self.assertFalse(missing[where].any())
        np.testing.assert_array_equal(out, self.grid[where])
        alternative = self.grid.copy()
        alternative[missing] = 255 - alternative[missing]
        changed, copied = fill(alternative, missing)
        np.testing.assert_array_equal(out, changed)
        np.testing.assert_array_equal(donor, copied)
        return out

    def test_hole_and_clipped_edges(self):
        missing = np.zeros(self.grid.shape[:2], bool)
        missing[8:19, 10:28] = True
        missing[:7, :14] = True
        missing[26:, 36:] = True
        self.check_fill(missing)

    def test_horizon_and_repeating_texture(self):
        y, x = np.indices(self.grid.shape[:2])
        self.grid[..., 0] = y
        self.grid[..., 1] = 30 * (y > 15)
        self.grid[..., 2] = 25 * (x % 2)
        self.grid[..., 3] = 35 * (x % 2)
        self.grid[..., 4] = 12
        missing = (y > 7) & (y < 23) & (x >= 13) & (x < 27)
        np.testing.assert_array_equal(self.check_fill(missing), self.grid)

    def test_scattered_and_sparse(self):
        y, x = np.indices(self.grid.shape[:2])
        self.check_fill((y + x) % 2 == 1)
        missing = np.ones(y.shape, bool)
        missing[10, 15] = False
        self.check_fill(missing)

    def test_empty_and_invalid(self):
        mask = np.zeros(self.grid.shape[:2], bool)
        self.check_fill(mask)
        for bad in (~mask, mask[:-1], mask.astype("i")):
            with self.assertRaises(ValueError):
                fill(self.grid, bad)
        with self.assertRaises(ValueError):
            fill(self.grid[..., :4], mask)
