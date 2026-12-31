"""Synthetic relations on abstract rectangles."""

import unittest
from copy import deepcopy
from itertools import combinations

import numpy as np

from relations.layout import solve


def rect(x=0.5, y=0.5, w=0.3, h=0.3):
    return {"center": [x, y], "size": [w, h], "other": [42]}


def edge(i, j, hard=None, vector=(0, 0, 0), weight=1):
    return {"i": i, "j": j, "hard": hard, "vector": list(vector), "weight": weight}


class LayoutTests(unittest.TestCase):
    def check(self, layers, edges):
        before = deepcopy((layers, edges))
        result = solve(layers, edges)
        self.assertEqual(before, (layers, edges))
        self.assertEqual(result, solve(layers, edges))
        self.assertEqual(len(result), len(layers))
        self.assertTrue(all(a["other"] == [42] for a in result))
        centers = np.array([a["center"] for a in result])
        size = np.array([a["size"] for a in result])
        original = np.array([a["size"] for a in layers])
        np.testing.assert_allclose(
            size[:, 0] / size[:, 1], original[:, 0] / original[:, 1]
        )
        self.assertTrue((centers - size / 2 >= 0.04999).all())
        self.assertTrue((centers + size / 2 <= 0.95001).all())
        for i, j in combinations(range(len(layers)), 2):
            overlap = (size[i] + size[j]) / 2 - abs(centers[i] - centers[j])
            self.assertTrue((overlap <= 0.200001 * np.minimum(size[i], size[j])).any())
        return centers, size

    def test_no_edges_unchanged_and_independent(self):
        layers = [rect(0.2), rect(0.8)]
        same = solve(layers, [])
        self.assertEqual(same, layers)
        same[0]["other"].append(7)
        self.assertEqual(layers[0]["other"], [42])

    def test_explicit_constraints_beat_conflicting_vectors(self):
        layers = [rect(0.8), rect(0.65), rect(0.2), rect(0.5, 0.9, 0.25, 0.4)]
        edges = [
            edge(0, 1, "left", (1, 1, 0)),
            edge(2, 1, "right", (-1, 0, 0)),
            edge(3, 1, "above", (0, 1, 0)),
            edge(2, 3, "below"),
        ]
        centers, size = self.check(layers, edges)
        for a, b, axis in [(0, 1, 0), (1, 2, 0), (3, 1, 1), (3, 2, 1)]:
            self.assertGreater(
                centers[b, axis] - centers[a, axis], (size[a, axis] + size[b, axis]) / 2
            )

    def test_beside_and_competing_paths(self):
        layers = [rect() for _ in range(3)]
        edges = [
            edge(0, 2, "beside", (-1, 0, 0)),
            edge(2, 1, "left"),
            edge(1, 0, "left"),
        ]
        centers, _ = self.check(layers, edges)
        self.assertTrue(centers[0, 0] > centers[1, 0] > centers[2, 0])

    def test_weighted_scale_and_direction(self):
        layers = [rect(), rect()]
        edges = [
            edge(0, 1, vector=(1, 0, np.log(2)), weight=20),
            edge(0, 1, vector=(-1, 0, -np.log(2)), weight=0.1),
        ]
        centers, size = self.check(layers, edges)
        self.assertGreater(centers[0, 0], centers[1, 0])
        self.assertAlmostEqual(size[0, 0] / size[1, 0], 2, delta=0.04)

    def test_contact_and_disconnected_nodes(self):
        layers = [rect(), rect()]
        c, s = self.check(layers, [edge(0, 1)])
        self.assertAlmostEqual(np.linalg.norm(c[0] - c[1]), 0.8 * s[0, 0])
        self.check([*layers, rect(w=0.15), rect(h=0.25)], [edge(0, 1)])

    def test_chain_and_cycle(self):
        layers = [rect() for _ in range(12)]
        edges = [edge(i, i + 1, "above") for i in range(11)]
        centers, size = self.check(layers, edges)
        self.assertTrue((np.diff(centers[:, 1]) > size[0, 1]).all())
        with self.assertRaises(ValueError):
            solve(layers, [*edges, edge(11, 0, "above")])
