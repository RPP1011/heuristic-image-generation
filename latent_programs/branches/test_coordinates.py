"""Synthetic checks for hierarchical color coordinates."""

import unittest

import numpy as np

from branches.coordinates import Coordinates


def fixture(h, w):
    rng = np.random.default_rng(96)
    grid = rng.integers(256, size=(h, w, 5), dtype=np.uint8)
    grid[..., :3] %= 32
    grid[..., 4] %= 16
    return grid


class TestCoordinates(unittest.TestCase):
    def setUp(self):
        self.grid = fixture(2, 3)
        self.tree = np.array([[3, 0], [5, 1], [6, 4], [2, 7], [9, 8]])
        self.data = Coordinates(self.grid, self.tree)

    def test_values_and_independence(self):
        original = self.grid.copy()
        self.grid.fill(0)
        self.tree.fill(0)
        rgb = original.reshape(-1, 5)[:, :3].astype(float)
        np.testing.assert_allclose(self.data.root, rgb.mean(axis=0))
        np.testing.assert_allclose(
            self.data.detail[2], rgb[[3, 0]].mean(axis=0) - rgb[4]
        )
        np.testing.assert_array_equal(self.data.decode(), original)
        self.assertIsNone(self.data.root.base)
        self.assertIsNone(self.data.detail.base)

    def test_shifts_are_local_and_reversible_even_after_preview(self):
        for node, leaves in [
            (0, [0]),
            (8, [3, 0, 4]),
            (9, [2, 5, 1]),
            (10, list(range(6))),
        ]:
            delta = np.array([45, -48, 3])
            shifted = self.data.shift(node, delta)
            expected = self.grid.copy().reshape(-1, 5)
            expected[leaves, :3] = (expected[leaves, :3] + delta).clip(0, 31)
            np.testing.assert_array_equal(shifted.decode().reshape(-1, 5), expected)
            restored = shifted.shift(node, -delta)
            np.testing.assert_array_equal(restored.decode(), self.grid)
            np.testing.assert_allclose(restored.detail, self.data.detail, atol=1e-12)
            np.testing.assert_allclose(restored.root, self.data.root)
        np.testing.assert_array_equal(self.data.decode(), self.grid)

    def test_silence(self):
        for node, leaves in [
            (1, [1]),
            (6, [3, 0]),
            (8, [3, 0, 4]),
            (10, list(range(6))),
        ]:
            edited = self.data.silence(node)
            self.assertIsNot(edited, self.data)
            expected = self.grid.copy().reshape(-1, 5)
            expected[leaves, :3] = np.rint(expected[leaves, :3].mean(axis=0))
            np.testing.assert_array_equal(edited.decode().reshape(-1, 5), expected)
            np.testing.assert_array_equal(edited.root, self.data.root)
        np.testing.assert_array_equal(self.data.decode(), self.grid)

    def test_deep_unbalanced_tree(self):
        n = 2200
        tree = np.column_stack((np.arange(n - 1, 2 * n - 2), np.arange(n - 1)))
        grid = fixture(1, n)
        data = Coordinates(grid, tree)
        np.testing.assert_array_equal(data.decode(), grid)
        np.testing.assert_array_equal(
            data.shift(0, [100] * 3).shift(0, [-100] * 3).decode(), grid
        )
        np.testing.assert_array_equal(data.silence(2 * n - 2).detail, 0)

    def test_one_cell(self):
        grid = fixture(1, 1)
        data = Coordinates(grid, np.empty((0, 2), dtype=int))
        np.testing.assert_array_equal(data.silence(0).decode(), grid)
        np.testing.assert_array_equal(data.shift(0, [0, 0, 32]).decode()[0, 0, 2], 31)

    def test_validation(self):
        for grid in (
            self.grid.astype(float),
            self.grid[0],
            self.grid[:0],
            self.grid + 32,
        ):
            with self.assertRaises(ValueError):
                Coordinates(grid, self.tree)
        for tree in (
            self.tree[:-1],
            self.tree.astype(float),
            self.tree - 1,
            self.tree[::-1],
            self.tree * 0,
        ):
            with self.assertRaises(ValueError):
                Coordinates(self.grid, tree)
        for node in (-1, 11, 2.5, True):
            with self.assertRaises(ValueError):
                self.data.silence(node)
        for delta in ([1, 2], np.nan, [1, np.inf, 3]):
            with self.assertRaises(ValueError):
                self.data.shift(0, delta)
