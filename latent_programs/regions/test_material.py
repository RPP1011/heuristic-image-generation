"""Synthetic masks, colored cells and monochrome shading probes."""

import unittest

import numpy as np

from regions.material import recolor
from regions.palette import PALETTE


def grid(values):
    values = np.array(values, np.uint8)
    a = np.zeros((*values.shape, 5), np.uint8)
    a[..., :3] = values[..., None]
    a[..., 3] = np.arange(values.size).reshape(values.shape)
    a[..., 4] = a[..., 3] % 16
    return a


class TestMaterial(unittest.TestCase):
    def test_midtone_transfer_including_uniform_black_and_white(self):
        for key, swatch in PALETTE.items():
            for v in [0, 15, 31]:
                with self.subTest(key=key, v=v):
                    out = recolor(grid([[v]]), [[1]], key)
                    np.testing.assert_array_equal(out[0, 0, :3], swatch)

    def test_light_and_dark_details_survive(self):
        a = grid(np.full((11, 11), 15))
        a[5, 3, :3] = 0
        a[5, 7, :3] = 31
        for key in PALETTE:
            with self.subTest(key=key):
                out = recolor(a, np.ones(a.shape[:2]), key)
                np.testing.assert_array_equal(out[5, 3, :3], [0, 0, 0])
                np.testing.assert_array_equal(out[5, 7, :3], [31, 31, 31])
                # No halo around either feature at the original midtone.
                np.testing.assert_array_equal(out[5, 4, :3], PALETTE[key])
                np.testing.assert_array_equal(out[5, 6, :3], PALETTE[key])

    def test_local_shading_and_gamut(self):
        a = grid([[12, 12, 12, 12, 8, 12, 16, 12, 12, 12, 12]])
        for key in PALETTE:
            out = recolor(a, np.ones((1, 11)), key)
            y = out[0, 4:7, :3] @ np.array([0.299, 0.587, 0.114])
            self.assertTrue((np.diff(y) >= 2).all(), key)
            self.assertLessEqual(out[..., :3].max(), 31)
            np.testing.assert_array_equal(out[..., 3:], a[..., 3:])

    def test_soft_selection_and_strength(self):
        a = grid([[10, 10, 10]])
        before = a.copy()
        half = recolor(a, [[0, 0.5, 1]], "red")
        np.testing.assert_array_equal(a, before)
        np.testing.assert_array_equal(
            half[0, :, :3], [[10, 10, 10], [18, 7, 7], [26, 4, 4]]
        )
        np.testing.assert_array_equal(
            recolor(a, [[1, 1, 1]], "red", strength=0.5)[0, 0, :3], half[0, 1, :3]
        )

    def test_only_selected_cells_contribute(self):
        rng = np.random.default_rng(87)
        a = grid(rng.integers(32, size=(12, 10)))
        alpha = rng.integers(0, 3, size=a.shape[:2]) / 2
        out = recolor(a, alpha, "blue")
        np.testing.assert_array_equal(out[alpha == 0], a[alpha == 0])
        a[alpha == 0, :3] = 31
        revised = recolor(a, alpha, "blue")
        np.testing.assert_array_equal(revised[alpha > 0], out[alpha > 0])
        np.testing.assert_array_equal(revised[..., 3:], a[..., 3:])

    def test_noop_and_validation(self):
        a = grid([[10]])
        for mask, color, strength in [
            ([[1]], None, 1),
            ([[0]], "orange", 1),
            ([[1]], "blue", 0),
        ]:
            out = recolor(a, mask, color, strength=strength)
            np.testing.assert_array_equal(out, a)
            self.assertFalse(np.shares_memory(a, out))
        for mask in [[[2]], [[float("nan")]], [[1, 1]]]:
            with self.assertRaises(ValueError):
                recolor(a, mask, "green")
        with self.assertRaises(ValueError):
            recolor(a, [[1]], "red", strength=-0.1)
        with self.assertRaises(ValueError):
            recolor(a, [[1]], "unknown")
