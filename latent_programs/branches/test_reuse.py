"""Synthetic checks for within-photo matching, LCA and tie accounting."""

import json
import unittest

import numpy as np

from branches.reuse import common_area, scores, summarize, triplets


class ReuseTests(unittest.TestCase):
    def setUp(self):
        # Foreground at 0 and 1, background at 2 and 3. Only 0,1,2 are
        # active, so anchor 0 has an exact radial match and 1 a near match.
        self.grid = np.zeros((2, 2, 5), dtype=np.uint8)
        self.grid[..., 3] = 7
        self.grid[..., 4] = [[1, 2], [3, 0]]
        self.mask = np.array([[True, True], [False, False]])
        self.tree = np.array([[0, 1], [2, 3], [4, 5]])

    def test_match_determinism_and_active_ids(self):
        count, pairs = triplets(self.grid, self.mask, 12)
        self.assertEqual(count, 2)
        self.assertEqual(set(map(tuple, pairs)), {(0, 1, 2), (1, 0, 2)})
        self.grid[..., :3] = 31
        np.testing.assert_array_equal(triplets(self.grid, self.mask, 12)[1], pairs)
        self.grid[1, 0, 3] = 8
        count, empty = triplets(self.grid, self.mask, 12)
        self.assertEqual(count, 0)
        self.assertEqual(empty.shape, (0, 3))
        stats = scores(self.grid, self.tree, empty)
        out = summarize([stats], "matched")
        self.assertEqual(out["images"], 0)
        self.assertIsNone(out["tree"]["image_accuracy"])
        json.dumps(out, allow_nan=False)

    def test_excludes_farther_distractors(self):
        grid = np.ones((1, 6, 5), dtype=np.uint8)
        grid[0, 2:5, 4] = 0
        count, matches = triplets(
            grid, np.array([[True, True, False, False, False, False]]), 2
        )
        self.assertEqual(count, 2)
        self.assertEqual(len(matches), 0)

    def test_lca(self):
        first = np.array([0, 1, 1, 3, 2, 3])
        second = np.array([1, 0, 3, 0, 3, 3])
        np.testing.assert_array_equal(
            common_area(self.tree, first, second), [2, 2, 4, 4, 2, 1]
        )
        np.testing.assert_array_equal(first, [0, 1, 1, 3, 2, 3])

    def test_ties_and_averaging(self):
        _, pairs = triplets(self.grid, self.mask, 0)
        a = scores(self.grid, self.tree, pairs)
        self.assertEqual(a["matched"]["tree"], {"wins": 2, "ties": 0})
        self.assertEqual(a["equal_distance"]["trials"], 1)
        self.assertEqual(a["equal_distance"]["distance"], {"wins": 0, "ties": 1})
        self.assertEqual(a["matched_rgb"]["rgb"], {"wins": 0, "ties": 2})
        self.grid[0, 1, :3] = 31
        b = scores(self.grid, np.array([[0, 2], [1, 3], [5, 4]]), np.array([[0, 1, 2]]))
        self.assertEqual(b["matched_rgb"]["trials"], 0)
        self.assertEqual(b["matched"]["rgb"], {"wins": 0, "ties": 0})
        result = summarize([a, b], "matched")
        self.assertEqual(result["tree"]["image_accuracy"], 0.5)
        self.assertAlmostEqual(result["tree"]["pooled_accuracy"], 2 / 3)
        self.assertEqual(result["tree_minus_chance"]["mean"], 0)
        self.assertEqual(result, summarize([a, b], "matched"))
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
