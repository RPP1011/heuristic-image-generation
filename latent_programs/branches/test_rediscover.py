"""Synthetic tree and edit replay tests."""

import json
import unittest

import numpy as np

import codec
from branches.affinity import DIMS
from branches.rediscover import METHODS, _stats, compare, replay


class RediscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tree = np.array([[0, 1], [2, 3], [4, 5]])

    def test_merge_order_swaps_identity(self):
        other = np.array([[2, 3], [0, 1], [4, 5]])
        r = compare(self.tree, other, 4, 0, 2)
        self.assertEqual(r["frozen"]["iou"], 1)
        self.assertEqual(r["same_node"]["iou"], 0)
        self.assertFalse(r["same_node"]["contains_anchor"])
        for method in ("point_64", "point_area"):
            self.assertEqual(r[method]["node"], 5)
            self.assertEqual(r[method]["iou"], 1)

    def test_same_anchor_can_still_change_the_region(self):
        other = np.array([[0, 2], [1, 3], [4, 5]])
        r = compare(self.tree, other, 4, 0, 2)
        self.assertEqual(r["point_area"]["iou"], 1 / 3)
        self.assertTrue(r["point_area"]["contains_anchor"])

    def test_exact_half_excluded_from_failures(self):
        r = compare(self.tree, self.tree, 4, 0, 1)
        stats = _stats([{"image": 7, "case": r}], "case", "point_64")
        self.assertEqual(stats["median"], 0.5)
        self.assertEqual(stats["below_half"], 0)
        self.assertEqual(stats["worst_image"], 7)

    def test_both_replays_on_uniform_grid(self):
        grid = np.zeros((8, 8, 5), dtype=np.uint8)
        grid[..., :3] = 13
        params = {"full": np.full(np.prod(DIMS), 0.5)}
        original = grid.copy()
        row = replay(grid, codec.dct(), params, budget=8)
        np.testing.assert_array_equal(grid, original)
        json.dumps(row, allow_nan=False)
        for case in ("no_edit", "color"):
            self.assertEqual(row[case]["changed_codes"], 0)
            for method in METHODS:
                self.assertEqual(row[case][method]["iou"], 1)
