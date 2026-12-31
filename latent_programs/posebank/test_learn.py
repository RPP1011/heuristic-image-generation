"""Synthetic checks for coordinate conventions, missing data and support."""

import unittest

import numpy as np

from posebank.learn import axes, learn, relative


class LearnTests(unittest.TestCase):
    def setUp(self):
        line = np.column_stack((np.linspace(-12, 12, 64), np.zeros(64)))
        self.paths = np.stack([line - [60, 0], line + [60, 0]])

    def test_global_similarity_cancels(self):
        angle = np.deg2rad(51)
        c, s = np.cos(angle), np.sin(angle)
        observed = self.paths @ [[c, s], [-s, c]] * 1.4 + [70, 20]
        result = relative(self.paths, observed, np.array([1, 2]))
        np.testing.assert_allclose(result, 0, atol=1e-10)

    def test_opposite_turns_and_relative_scale(self):
        observed = self.paths.copy()
        # This pair of opposite turns leaves the overall similarity unchanged.
        for sign, line in zip([1, -1], observed):
            center = line.mean(0)
            theta = np.deg2rad(18 * sign)
            c, s = np.cos(theta), np.sin(theta)
            line[:] = center + (line - center) @ [[c, s], [-s, c]]
        result = relative(self.paths, observed, np.ones(2))
        np.testing.assert_allclose(result, [[0, 0, 18, 0], [0, 0, -18, 0]], atol=1e-9)
        observed[0] = (observed[0] - observed[0].mean(0)) * 1.2 + observed[0].mean(0)
        result = relative(self.paths, observed, np.ones(2))
        self.assertAlmostEqual(result[0, 3] - result[1, 3], 100 * np.log(1.2))

    def test_covariation_without_unsupported_motion(self):
        rows = np.full((16, 3, 4), np.nan)
        rows[:, :2] = 0
        rows[:3, 2] = 100
        rows[:, 0, 0] = np.tile([-8, 8], 8)
        rows[:, 1, 0] = -rows[:, 0, 0]
        rows[:, 0, 2] = np.tile([-6, -6, 6, 6], 4)
        rows[:, 1, 2] = -rows[:, 0, 2]
        modes, evidence = axes(rows, np.full(3, 40))
        self.assertEqual(len(evidence), 2)
        self.assertTrue(np.all(modes[:, 2] == 0))
        self.assertTrue(np.all(modes[:, 0] == -modes[:, 1]))
        self.assertGreater(abs(modes[0, 0, 0]), 0)
        self.assertGreater(abs(modes[1, 0, 2]), 0)

    def test_single_stroke_and_outlier_cannot_create_a_mode(self):
        program = {"parts": [{"points": self.paths[0].tolist()}]}
        result = learn(program, [[self.paths[0].T.tolist()]] * 48)
        self.assertEqual(result["observed"], [None] * 48)
        self.assertFalse(np.any(result["modes"]))
        rows = np.zeros((48, 2, 4))
        rows[0, 0, 1] = 200
        modes, evidence = axes(rows, np.ones(2))
        self.assertFalse(evidence)
        self.assertFalse(np.any(modes))

    def test_part_order_after_pen_reversal(self):
        lines = self.paths + 127.5
        program = {"parts": [{"points": line.tolist()} for line in lines]}
        drawing = [line[::-1].T.tolist() for line in lines[::-1]]
        result = learn(program, [drawing] * 5)
        self.assertEqual(result["support"], [5, 5])
        self.assertEqual(result["correspondences"][0]["matches"], [[0, 1], [1, 0]])
        np.testing.assert_allclose(result["observed"], 0, atol=1e-4)
        self.assertFalse(np.any(result["modes"]))


if __name__ == "__main__":
    unittest.main()
