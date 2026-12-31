"""Synthetic cell grids exercise the editor independently of the model."""

import unittest

import numpy as np

from regions.palette import PALETTE, recolor


class TestPalette(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.code = rng.integers(32, size=(6, 7, 5), dtype=np.uint8)
        self.code[..., 3] = rng.integers(256, size=(6, 7))
        self.code[..., 4] %= 16
        self.mask = np.zeros((6, 7))
        self.mask[1:4, 2:5] = 1

    def test_locality_and_slots(self):
        before = self.code.copy()
        out = recolor(self.code, self.mask, "red")
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(before, self.code)
        np.testing.assert_array_equal(
            out[~self.mask.astype(bool)], before[~self.mask.astype(bool)]
        )
        np.testing.assert_array_equal(out[..., 3:], before[..., 3:])
        self.assertTrue((out[..., :3] != before[..., :3]).any())

    def test_no_op_is_an_independent_copy(self):
        for mask, color in [
            (self.mask, None),
            (self.mask, ""),
            (self.mask * 0, "pink"),
        ]:
            out = recolor(self.code, mask, color)
            self.assertFalse(np.shares_memory(out, self.code))
            np.testing.assert_array_equal(out, self.code)

    def test_feather_and_background_independence(self):
        self.code[..., :3] = 10
        self.mask[1:4, 2] = 0.5
        before = recolor(self.code, self.mask, "red")
        np.testing.assert_array_equal(before[2, 2, :3], [18, 7, 7])
        np.testing.assert_array_equal(before[2, 3, :3], [26, 4, 4])
        self.code[self.mask == 0, :3] = 31
        after = recolor(self.code, self.mask, "red")
        np.testing.assert_array_equal(after[self.mask > 0], before[self.mask > 0])

    def test_palette_keeps_shading(self):
        ramp = np.zeros((1, 5, 5), np.uint8)
        ramp[0, :, :3] = np.array([0, 8, 15, 22, 30])[:, None]
        for color, base in PALETTE.items():
            with self.subTest(color=color):
                rgb = recolor(ramp, np.ones((1, 5)), color)[0, :, :3]
                self.assertLessEqual(rgb.max(), 31)
                self.assertTrue((np.diff(rgb.mean(axis=1)) > 0).all())
                np.testing.assert_array_equal(rgb[2], base)

    def test_invalid_input(self):
        for invalid in [
            np.ones((6, 7, 1)),
            self.mask - 0.1,
            self.mask * 2,
            self.mask + np.nan,
        ]:
            with self.assertRaises(ValueError):
                recolor(self.code, invalid, "blue")
        with self.assertRaises(ValueError):
            recolor(self.code, self.mask, "unknown")
