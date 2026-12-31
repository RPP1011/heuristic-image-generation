"""Synthetic partition transfer checks. No learned weights or data files."""

import json
import unittest

import numpy as np

from assembly.part_transfer import consistency, transfer


class PartTransferTest(unittest.TestCase):
    def test_fresh_samples_and_permuted_ids(self):
        rng = np.random.default_rng(331)
        centers = np.array(
            [[0, 0, 0], [-0.6, 0, 0], [0.6, 0, 0], [0, 0.6, 0], [0, -0.6, 0]]
        )

        def sample(n):
            ids = rng.integers(5, size=n)
            return centers[ids] + rng.uniform(-0.04, 0.04, (n, 3)), ids

        source = sample(2048)
        x, ids = sample(2048)
        permute = np.array([3, 0, 4, 2, 1])
        target = (x, permute[ids])
        probe = sample(800)[0]
        for simple in (True, False):
            match = transfer(*source, *target, simple=simple)
            self.assertEqual(match["match"], permute.tolist())
            stats = consistency(*source, *target, match, probe)
            self.assertEqual(stats["mean"], 1.0)
            self.assertEqual(stats["per_group"], [1.0] * 5)
            json.dumps([match, stats], allow_nan=False)

    def test_shape_breaks_misleading_center_match(self):
        # Two diagonal rods have identical box extents. Their centers trade
        # places slightly between observations, while the diagonals persist.
        t = np.linspace(-1, 1, 31)
        x = np.column_stack([t, t, np.zeros_like(t)])
        rods = np.vstack([x, x * [1, -1, 1]])
        ids = np.repeat([0, 1], len(t))
        dz = (2 * ids[:, None] - 1) * [0, 0, 0.01]
        args = (rods + dz, ids, rods - dz, 1 - ids)
        self.assertEqual(transfer(*args, simple=True)["match"][:2], [0, 1])
        self.assertEqual(transfer(*args)["match"][:2], [1, 0])

    def test_assignment_is_global(self):
        # Both source centroids prefer the first target. The minimum total
        # puts the second source there and reserves the far one for the first.
        a = np.array([[1.0, 0, 0], [0.0, 0, 0]])
        b = np.array([[0.0, 0, 0], [4.0, 0, 0]])
        result = transfer(a, [3, 4], b, [2, 1], simple=True)
        self.assertEqual(result["match"], [-1, -1, -1, 1, 2])
        self.assertEqual(result["cost"], [None, None, None, 3.0, 0.0])

    def test_lost_group_and_empty_union(self):
        a = np.array([[0, 0, 0], [2, 0, 0], [5, 0, 0]])
        args = (a, [0, 2, 4], a[:2], [3, 1])
        assignment = transfer(*args)
        self.assertEqual(assignment["match"], [3, -1, 1, -1, -1])
        stats = consistency(*args, assignment["match"], a)
        self.assertEqual(stats["per_group"], [1.0, None, 0.5, None, 0.0])
        self.assertEqual(stats["mean"], 0.5)
        partial = consistency(*args, assignment, a[:1])
        self.assertEqual(partial["per_group"], [1.0, None, None, None, None])

    def test_new_group_competes_for_probe_points(self):
        x = np.eye(3)
        args = (x, [1, 1, 1], x, [4, 4, 0])
        stats = consistency(*args, transfer(*args), x)
        self.assertAlmostEqual(stats["mean"], 2 / 3)

    def test_invalid_data(self):
        x = np.eye(3)
        with self.assertRaises(ValueError):
            transfer(x, [0, 1, 2], x, [0, 1, 5])
        with self.assertRaises(ValueError):
            consistency(x, [0, 1, 2], x, [0, 1, 2], [0, 0, 1, -1, -1], x)
        with self.assertRaises(ValueError):
            consistency(x, [0, 1, 2], x, [0, 1, 2], [0, 1, 2, -1, -1], np.empty((0, 3)))


if __name__ == "__main__":
    unittest.main()
