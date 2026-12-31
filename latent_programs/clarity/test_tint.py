"""Synthetic 5-bit RGB cells only."""

import unittest

import numpy as np

from clarity.tint import recolor
from regions.palette import PALETTE


class TintTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.code = rng.integers(32, size=(10, 10, 5), dtype=np.uint8)
        self.mask = np.ones((10, 10))
        self.code[..., :3] = [24, 4, 4]

    def test_surface_and_contrasting_materials(self):
        self.code[:3, :, :3] = np.array([[1, 1, 1], [31, 31, 31], [3, 24, 3]])[
            :, None, :
        ]
        before = self.code.copy()
        out = recolor(self.code, self.mask, "blue")
        np.testing.assert_array_equal(self.code, before)
        np.testing.assert_array_equal(out[:3], before[:3])
        np.testing.assert_array_equal(out[..., 3:], before[..., 3:])
        self.assertTrue((out[3:, :, :3] == PALETTE["blue"]).all())
        self.assertEqual(out.dtype, np.uint8)

    def test_shading_with_flat_dark_detail(self):
        self.code[:2, :, :3] = 1
        self.code[2:, :, :3] = np.arange(12, 20)[:, None, None]
        out = recolor(self.code, self.mask, "red")
        np.testing.assert_array_equal(out[:2], self.code[:2])
        rgb = out[2:, 0, :3]
        self.assertTrue((rgb[:, 0] > rgb[:, 1] + 15).all())
        self.assertTrue((np.diff(rgb.mean(1)) > 0).all())

    def test_weighted_selection(self):
        self.code[:7, :, :3] = 30
        self.mask[:6] = 0
        self.mask[6] = 0.1
        self.mask[7] = 0.5
        before = self.mask.copy()
        out = recolor(self.code, self.mask, "green")
        np.testing.assert_array_equal(before, self.mask)
        np.testing.assert_array_equal(out[:7], self.code[:7])
        np.testing.assert_array_equal(out[7, 0, :3], [14, 12, 6])
        np.testing.assert_array_equal(out[8, 0, :3], PALETTE["green"])

    def test_no_op_and_validation(self):
        for mask, color in [
            (self.mask, None),
            (self.mask, ""),
            (self.mask * 0, "gray"),
        ]:
            out = recolor(self.code, mask, color)
            self.assertFalse(np.shares_memory(out, self.code))
            np.testing.assert_array_equal(out, self.code)
        for mask in [self.mask + np.nan, self.mask * 2, self.mask[:, 0]]:
            with self.assertRaises(ValueError):
                recolor(self.code, mask, "red")
        with self.assertRaises(ValueError):
            recolor(self.code, self.mask, "unknown")


if __name__ == "__main__":
    unittest.main()
