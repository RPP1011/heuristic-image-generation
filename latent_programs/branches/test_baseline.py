"""Synthetic controls for topology, contiguity and Ward's objective."""

import itertools
import unittest

import numpy as np

from branches.baseline import fixed, ward


def _touches(left, right, width):
    for i in left:
        if i - width in right or i + width in right:
            return True
        if (i % width and i - 1 in right) or ((i + 1) % width and i + 1 in right):
            return True
    return False


class BaselineTests(unittest.TestCase):
    def test_connected_tree_and_immutability(self):
        rng = np.random.default_rng(27)
        for h, w in [(32, 32), (3, 5), (1, 1), (8, 1), (1, 9)]:
            for method in [ward, fixed]:
                grid = rng.integers(32, size=(h, w, 5), dtype=np.uint8)
                before = grid.copy()
                children = method(grid)
                np.testing.assert_array_equal(before, grid)
                self.assertEqual(children.shape, (h * w - 1, 2))
                self.assertIn(children.dtype.kind, "iu")
                active = {i: {i} for i in range(h * w)}
                for parent, (a, b) in enumerate(children, h * w):
                    left, right = active.pop(a), active.pop(b)
                    self.assertTrue(_touches(left, right, w))
                    active[parent] = left | right
                self.assertEqual(active, {2 * h * w - 2: set(range(h * w))})

    def test_ward_matches_exhaustive_adjacent_costs(self):
        # Recompute every legal mean and cost independently after every merge.
        rng = np.random.default_rng(18)
        for _ in range(8):
            grid = rng.integers(32, size=(3, 4, 5), dtype=np.uint8)
            rgb = grid[..., :3].reshape(-1, 3)
            active = {i: {i} for i in range(12)}
            for parent, pair in enumerate(ward(grid), 12):
                scores = []
                for a, b in itertools.combinations(active, 2):
                    left, right = active[a], active[b]
                    if not _touches(left, right, 4):
                        continue
                    m, n = len(left), len(right)
                    diff = rgb[list(left)].mean(0) - rgb[list(right)].mean(0)
                    scores.append(
                        (round(m * n / (m + n) * (diff @ diff), 9), m + n, a, b)
                    )
                i, j = min(scores)[2:]
                self.assertEqual(tuple(pair), (i, j))
                active[parent] = active.pop(i) | active.pop(j)

    def test_values_used(self):
        a = np.zeros((2, 3, 5), dtype=np.uint8)
        a[..., 0] = [[0, 10, 31], [31, 11, 0]]
        # Equal diagonal colours cannot merge. The middle column is closest.
        self.assertEqual(tuple(ward(a)[0]), (1, 4))
        b = a.copy()
        b[..., 3:] = np.arange(12).reshape(2, 3, 2)
        np.testing.assert_array_equal(ward(a), ward(b))
        np.testing.assert_array_equal(fixed(a), fixed(31 - a))
        np.testing.assert_array_equal(
            fixed(a), [[0, 3], [1, 4], [2, 5], [7, 8], [6, 9]]
        )

    def test_balance_and_determinism(self):
        grid = np.zeros((32, 32, 5), dtype=np.uint8)
        np.testing.assert_array_equal(ward(grid), ward(grid))
        sizes = [1] * 1024
        for left, right in fixed(grid):
            self.assertEqual(sizes[left], sizes[right])
            sizes.append(sizes[left] + sizes[right])


if __name__ == "__main__":
    unittest.main()
