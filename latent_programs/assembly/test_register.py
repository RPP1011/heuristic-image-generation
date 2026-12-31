"""Standalone geometric tests, with no model files or reference data."""

import json
import unittest

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from assembly.register import _ORDERS, _axes, align


def surface(rng, n):
    # Asymmetric smooth surface with curved normals and off-center mass.
    x = rng.normal(size=(n, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x *= 1 + 0.33 * x[:, :1] ** 3 + 0.28 * x[:, 1:2] * x[:, 2:3]
    return x * [1, 0.8, 0.6] + [0.12, -0.12, 0.08]


def error(source, target, r):
    distances = cdist(source @ r, target)
    return (distances.min(axis=0).mean() + distances.min(axis=1).mean()) / 2


class RegistrationTests(unittest.TestCase):
    def test_exact_and_proper(self):
        rng = np.random.default_rng(26)
        source = surface(rng, 125)
        r = Rotation.from_rotvec([1.7, -0.8, 1.2]).as_matrix()
        target = rng.permutation(source @ r)
        rotations, trace = align(source, target)
        json.dumps(trace, allow_nan=False)
        self.assertEqual(set(rotations), {"axes", "coarse", "refine"})
        for name, result in rotations.items():
            np.testing.assert_allclose(result.T @ result, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(result), 1.0)
            np.testing.assert_allclose(result, r, atol=1e-11)
            self.assertAlmostEqual(
                trace[name + "_error"], error(source, target, result)
            )

    def test_complete_candidate_search(self):
        rng = np.random.default_rng(74)
        a, b = surface(rng, 137), surface(rng, 203)
        rotations, trace = align(a, b)
        self.assertEqual(len(np.unique(_ORDERS, axis=0)), 24)
        np.testing.assert_allclose(np.linalg.det(_ORDERS), 1.0)
        costs = sorted(error(a, b, r) for r in _axes(a) @ _ORDERS @ _axes(b).T)
        self.assertAlmostEqual(error(a, b, rotations["coarse"]), costs[0])
        self.assertAlmostEqual(trace["gap"], costs[1] - costs[0])
        self.assertAlmostEqual(trace["relative_gap"], 1 - costs[0] / costs[1])
        self.assertLessEqual(trace["refine_error"], trace["coarse_error"])
        self.assertEqual(len(trace["runs"]), 3)

    def test_independent_samples_and_outliers(self):
        rng = np.random.default_rng(17)
        r = Rotation.random(random_state=rng).as_matrix()
        source = surface(rng, 800)
        target = surface(rng, 950) @ r
        target[:23] = rng.uniform(-1.0, 1.0, (23, 3))
        before = source.copy()
        rotations, trace = align(source, target)
        residual = Rotation.from_matrix(rotations["refine"].T @ r)
        self.assertLess(np.degrees(residual.magnitude()), 2.0)
        self.assertLess(trace["refine_error"], trace["coarse_error"])
        np.testing.assert_array_equal(source, before)

    def test_symmetry_and_no_translation(self):
        corners = np.array(list(np.ndindex(2, 2, 2)), dtype=float)
        corners = (corners - 0.5) * [2, 3, 5]
        _, trace = align(corners, corners)
        self.assertEqual(trace["gap"], 0)
        self.assertEqual(trace["relative_gap"], 0)
        _, shifted = align(corners, corners + [5, 0, 0])
        self.assertGreater(shifted["refine_error"], 1.0)

    def test_invalid(self):
        points = np.eye(3)
        for invalid in (
            points[:2],
            points[:, :2],
            np.full((7, 3), np.nan),
            np.zeros((4, 3)),
        ):
            with self.assertRaises(ValueError):
                align(points, invalid)
