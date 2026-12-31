"""Synthetic geometry only, in pixel coordinates."""

import unittest

import numpy as np

from articulation.kinematics import LIMBS, rotate, solve, valid


def lengths(pose, limb):
    return np.linalg.norm(np.diff(pose[list(limb), :2], axis=0), axis=1)


class KinematicsTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.zeros((17, 3), dtype=int)
        for limb in LIMBS:
            self.pose[list(limb)] = [[10, 10, 2], [14, 10, 1], [14, 13, 2]]

    def test_forward_and_inverse_rotations(self):
        for root, middle, tip in LIMBS:
            with self.subTest(root=root):
                expected = self.pose.copy()
                expected[[middle, tip], :2] = [[10, 14], [7, 14]]
                moved = rotate(self.pose, root, 90)
                np.testing.assert_allclose(moved, expected)
                np.testing.assert_allclose(rotate(moved, root, -90), self.pose)
                expected = self.pose.copy()
                expected[tip, :2] = [17, 10]
                np.testing.assert_allclose(rotate(self.pose, middle, -90), expected)

    def test_choice_of_bend(self):
        for root, middle, tip in LIMBS:
            for bend in (-1, 1, None):
                moved = solve(self.pose, tip, [15, 10], bend)
                expected = self.pose.astype(float)
                expected[middle, :2] = [13.2, 10 + (bend or -1) * 2.4]
                expected[tip, :2] = [15, 10]
                np.testing.assert_allclose(moved, expected)
                np.testing.assert_allclose(solve(moved, tip, [15, 10]), expected)

    def test_clamps_and_folds(self):
        p = self.pose.copy()
        np.testing.assert_allclose(
            solve(p, 9, [10, -90])[[7, 9], :2], [[10, 6], [10, 3]]
        )
        np.testing.assert_allclose(solve(p, 9, [10, 10])[9, :2], [10.8, 10.6])
        p[9, :2] = [14, 16]  # Lower bone longer than upper
        np.testing.assert_allclose(
            solve(p, 9, [11, 10])[[7, 9], :2], [[6, 10], [12, 10]]
        )
        p[9, :2] = [14, 14]
        folded = solve(p, 9, [10, 10])
        np.testing.assert_array_equal(folded[[7, 9], :2], [[14, 10], [10, 10]])
        np.testing.assert_allclose(
            lengths(solve(folded, 9, [12, 11]), LIMBS[0]), [4, 4]
        )

    def test_straight_nearest_solution(self):
        p = self.pose.copy()
        p[9, :2] = [17, 10]
        self.assertGreater(solve(p, 9, [10, 15])[7, 0], 10)
        np.testing.assert_array_equal(solve(p, 9, [16, 10]), solve(p, 9, [16, 10], -1))

    def test_invalid_joints_are_preserved(self):
        p = self.pose.astype(float)
        p[7] = [np.nan, np.inf, 2]
        p[8, 2] = 0
        p[15, 2] = np.nan
        self.assertFalse(valid(p)[[7, 8, 15]].any())
        with np.errstate(all="raise"):
            for tip in [9, 10, 15]:
                np.testing.assert_array_equal(solve(p, tip, [2, 3]), p)
            np.testing.assert_array_equal(rotate(p, 7, 40), p)
            moved = rotate(p, 5, 90)
            np.testing.assert_array_equal(moved[7], p[7])
            np.testing.assert_allclose(moved[9], [7, 14, 2])
        p[7] = p[5]
        np.testing.assert_array_equal(solve(p, 9, [0, 5]), p)

    def test_many_targets_and_no_mutation(self):
        rng = np.random.default_rng(47)
        for limb in LIMBS:
            p = self.pose.astype(float)
            p[list(limb), :2] = rng.normal(50, 15, (3, 2))
            original = p.copy()
            root, _, tip = limb
            a, b = lengths(p, limb)
            for xy in rng.uniform(-20, 120, (60, 2)):
                out = solve(p, tip, xy)
                self.assertFalse(np.shares_memory(p, out))
                np.testing.assert_allclose(lengths(out, limb), [a, b], atol=1e-9)
                desired = np.linalg.norm(xy - p[root, :2])
                actual = np.linalg.norm(out[tip, :2] - p[root, :2])
                self.assertAlmostEqual(actual, np.clip(desired, abs(a - b), a + b))
            np.testing.assert_array_equal(p, original)

    def test_invalid_commands(self):
        for args in [(7, [1, 2]), (9, [np.nan, 0]), (9, [0]), (9, [1, 2], 0)]:
            with self.assertRaises(ValueError):
                solve(self.pose, *args)
        for args in [(15, 0), (13, np.inf)]:
            with self.assertRaises(ValueError):
                rotate(self.pose, *args)
        with self.assertRaises(ValueError):
            rotate(self.pose[:-1], 5, 30)
