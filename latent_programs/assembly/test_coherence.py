"""Synthetic checks for geometric and silhouette fragmentation."""

import unittest

import numpy as np

from .coherence import metrics


class CoherenceTest(unittest.TestCase):
    def setUp(self):
        self.masks = np.zeros((3, 128, 128), bool)

    def test_euclidean_boundary_and_transitive_connection(self):
        # First three form a chain, not a clique. Last two are too far apart
        # diagonally despite both per-axis differences being below 0.12.
        xyz = [[0, 0, 0], [0.12, 0, 0], [0.24, 0, 0], [0, 1, 1], [0.1, 0.9, 1]]
        self.assertEqual(metrics(xyz, self.masks)["loose3d"], 2 / 5)

    def test_duplicates_count_by_sample(self):
        xyz = np.array([[0, 0, 0]] * 3 + [[1, 1, 1]] * 2)
        self.assertEqual(metrics(xyz[::-1], self.masks)["loose3d"], 2 / 5)
        self.assertEqual(metrics(xyz[:1], self.masks)["loose3d"], 0)
        self.assertEqual(metrics(np.eye(3), self.masks)["loose3d"], 2 / 3)

    def test_per_view_connectivity_includes_diagonal(self):
        m = self.masks
        m[0, 0, 0] = m[0, 1, 1] = True
        m[1, 0, 0] = m[1, -1, -1] = True
        m[2, 0, :3] = m[2, 100, 100] = True
        out = metrics(np.zeros((1, 3)), m[:, ::-1])
        self.assertAlmostEqual(out["loose2d"], (0 + 0.5 + 0.25) / 3)
        self.assertAlmostEqual(out["area"], 8 / (3 * 128 * 128))
        self.assertTrue(all(type(x) is float for x in out.values()))

    def test_empty_and_full(self):
        self.assertEqual(
            metrics(np.empty((0, 3)), self.masks),
            {"loose3d": 1.0, "loose2d": 1.0, "area": 0.0},
        )
        self.assertEqual(
            metrics(np.zeros((2048, 3)), ~self.masks),
            {"loose3d": 0.0, "loose2d": 0.0, "area": 1.0},
        )

    def test_reference_breadth_first(self):
        xyz = np.random.default_rng(824).uniform(0, 0.8, (96, 3))
        edges = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2) <= 0.12
        unseen = set(range(len(xyz)))
        largest = 0
        while unseen:
            group = {unseen.pop()}
            queue = list(group)
            while queue:
                nodes = unseen.intersection(np.flatnonzero(edges[queue.pop()]))
                group.update(nodes)
                unseen.difference_update(nodes)
                queue.extend(nodes)
            largest = max(largest, len(group))
        self.assertEqual(metrics(xyz, self.masks)["loose3d"], 1 - largest / len(xyz))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            metrics([[np.nan, 0, 1]], self.masks)
        with self.assertRaises(ValueError):
            metrics([[0, 0, 0]], self.masks[0])
