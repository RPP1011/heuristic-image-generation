"""Structural controls for tiny shelf segments, with no reference labels."""

import unittest

import cv2 as cv
import numpy as np

from . import spine_shape


def _stacks(seed=2, count=4, repeat=False):
    """Draw independent spines or repeat one pattern across every level."""
    gen = np.random.default_rng(seed)
    g = np.full((108, 88), 35, np.float32)
    for j in range(count):
        row = 24 + j * 21
        g[row : row + 4] = 220
        col = 24
        while col < 60:
            w = int(gen.integers(1, 4))
            h = int(gen.integers(13, 18))
            color = int(gen.integers(42, 190))
            g[row - h : row, col : col + w] = color
            g[row - h + 3 : row - h + 5, col : col + w] += 30
            col += w
        if repeat and j:
            g[row - 17 : row] = g[7:24]
    return cv.GaussianBlur(
        (g + gen.normal(0, 5, g.shape)).clip(0, 255).astype("u1"), (3, 3), 0.44
    )


class SpineTests(unittest.TestCase):
    def test_only_measured_groups(self):
        for seed in (2, 8, 22):
            g = _stacks(seed)
            for view in [g, g[:, ::-1]]:
                with self.subTest(seed=seed):
                    fits = list(spine_shape.propose(view))
                    self.assertGreaterEqual(len(fits), 3)
                    levels = set()
                    for score, parts in fits:
                        [(role, polygon)] = parts
                        self.assertEqual(role, "book_group")
                        self.assertTrue(0 < score <= 1)
                        u, v = polygon.mean(0)
                        self.assertTrue(24 <= u <= 64)
                        level = int((v - 6) // 21)
                        self.assertNotIn(level, levels)
                        levels.add(level)
                        self.assertAlmostEqual(
                            polygon[:, 1].max(), 24 + 21 * level, delta=4
                        )

    def test_suppress_regular_windows_fences_and_single_rows(self):
        y, x = np.mgrid[:108, :88]
        fence = ((x % 5 < 2) * 150 + 30).astype("u1")
        windows = ((x % 7 < 4) & (y % 20 < 15)).astype("u1") * 140 + 20
        for g in [
            fence,
            windows,
            _stacks(repeat=True),
            _stacks(count=2),
            _stacks().T,
            np.zeros_like(fence),
        ]:
            self.assertFalse(list(spine_shape.propose(g)))

    def test_extend_until_plain_wall_or_repeated_mullions(self):
        g = np.full((48, 92), 130.0, "f")
        g[12:27, 16:76] = np.random.default_rng(0).integers(20, 190, size=60)
        g[27:30, :] = 228
        np.testing.assert_allclose(spine_shape._extend(g, 46, 26, 15), [16, 76], atol=2)
        for period in (2, 3, 4, 5):
            g[12:27, :] = (np.arange(g.shape[1]) % period < 1) * 145 + 20
            np.testing.assert_allclose(
                spine_shape._extend(g, 46, 26, 15), [37, 55], atol=2
            )
        g[12:27, :] = 130
        g[12:27, ::12] = 60
        self.assertEqual(spine_shape._extend(g, 46, 26, 15), [37, 55])
