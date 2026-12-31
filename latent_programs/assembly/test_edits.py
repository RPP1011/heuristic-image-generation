"""Procedural point clouds. No held-out examples or fitted model needed."""

import json
import unittest
from itertools import product

import numpy as np

from assembly.edits import _oracle, clicks, score


def line(n):
    return np.column_stack((np.linspace(-1, 1, n), np.zeros((n, 2))))


class EditTests(unittest.TestCase):
    def test_interleaved_parts(self):
        xyz = line(6)
        labels = np.arange(6) % 2
        parts = np.where(labels == 1, -10, 900000)
        rows = clicks(xyz, labels, xyz, parts)
        json.dumps(rows)
        self.assertEqual([r["anchor"] for r in rows], [2, 3])
        self.assertEqual([r["snap"] for r in rows], [2, 3])
        self.assertEqual([r["count"] for r in rows], [3, 3])
        result = score(xyz, labels, xyz, parts)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["group_iou"], 1)
        self.assertEqual(result["group_spill"], 0)
        self.assertAlmostEqual(result["nearest_iou"], 1 / 5)
        self.assertAlmostEqual(result["nearest_recall"], 1 / 3)
        self.assertAlmostEqual(result["nearest_spill"], 2 / 3)
        self.assertEqual(result["edited_fraction"], 0.5)

    def test_fragments_and_oracle(self):
        points = line(8)
        parts = np.arange(8) // 2
        labels = parts // 2
        result = score(points, labels, points, parts)
        self.assertEqual(result["oracle_iou"], 1)
        self.assertEqual(result["oracle_groups"], 2)
        self.assertEqual(result["group_iou"], 0.5)
        self.assertEqual(result["group_recall"], 0.5)
        self.assertEqual(result["group_spill"], 0)

    def test_support_cutoff_and_unequal_clouds(self):
        points = line(40)
        labels = np.array([1, 2, 2] + [3] * 37)
        xyz = line(1)
        parts = np.array([0])
        rows = clicks(points, labels, xyz, parts)
        self.assertEqual([r["label"] for r in rows], [2, 3])
        result = score(points, labels, xyz, parts)
        self.assertAlmostEqual(result["group_iou"], 39 / 80)
        self.assertAlmostEqual(result["group_spill"], 41 / 80)
        self.assertEqual(result["nearest_iou"], result["group_iou"])
        self.assertEqual(result["group_recall"], 1)

    def test_ties_and_duplicates(self):
        xyz = line(2)[[1, 0, 1]]
        parts = np.array([8, 3, 9])
        points = line(3)
        labels = np.array([2, 1, 1])
        rows = clicks(points, labels, xyz, parts)
        self.assertEqual(rows[0]["anchor"], 1)
        self.assertEqual(rows[0]["snap"], 0)
        self.assertEqual(rows[0]["group"], 8)
        self.assertEqual(score(points, labels, xyz, parts)["group_iou"], 1)

    def test_oracle_against_all_subsets(self):
        rng = np.random.default_rng(515)
        for _ in range(30):
            indices = rng.integers(0, 6, 50)
            target = rng.random(50) < 0.4
            best = max(
                ((m & target).sum() / (m | target).sum(), -sum(bits))
                for bits in product((0, 1), repeat=6)
                if (m := np.asarray(bits, dtype=bool)[indices]).any()
            )
            self.assertEqual(_oracle(target, indices), (best[0], -best[1]))

    def test_no_eligible_anchor(self):
        p = line(21)
        labels = np.arange(21)
        self.assertEqual(clicks(p, labels, p, labels), [])
        with self.assertRaises(ValueError):
            score(p, labels, p, labels)
        with self.assertRaises(ValueError):
            score(p, labels, p[:0], labels[:0])
