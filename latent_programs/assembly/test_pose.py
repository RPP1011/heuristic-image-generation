"""Disjoint observations, semantic isolation, bit allocation and replay."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .budget import Budget
from .memory import Memory, fingerprint
from .partition import partition
from .pose_transfer import boundaries, quantize, transfer
from .program import WEIGHTS, Vocabulary, points
from .render import view
from .replay import apply
from .rotate_data import shell, split
from .rotor import unpack_rotation


class PoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS) as w:
            cls.model = Vocabulary(w, "learned")

    def test_disjoint_observations(self):
        p = np.random.default_rng(134).uniform(-0.45, 0.45, (2048, 3))
        trial = split(2, p)
        self.assertFalse(set(trial.source_ids) & set(trial.reference_ids))
        other = np.setdiff1d(
            np.arange(2048), np.r_[trial.source_ids, trial.reference_ids]
        )
        self.assertEqual(len(other), 640)
        np.testing.assert_array_equal(shell(p[other] @ trial.rotation), trial.b)
        p[trial.reference_ids] = 0
        again = split(2, p)
        np.testing.assert_array_equal(trial.a, again.a)
        np.testing.assert_array_equal(trial.b, again.b)

    def test_object_relative_bands(self):
        points = np.random.default_rng(32).uniform(-0.45, 0.45, (64, 3))
        groups = partition(points)
        pose = Rotation.from_rotvec([0.2, -0.9, 0.5]).as_matrix()
        mapping = transfer(points, groups, points[::-1] @ pose, {"refine": pose})
        np.testing.assert_array_equal(mapping["refine"], groups[::-1])
        np.testing.assert_array_equal(mapping["nearest"], groups[::-1])

    def test_side_by_side(self):
        y = np.linspace(-0.8, 0.8, 100)
        left = np.column_stack((np.full(100, -0.5), y, 0 * y))
        right = left * [-1, 1, 1]
        xyz = np.vstack((left, right))
        groups = partition(xyz)
        np.testing.assert_array_equal(groups[:100], groups[100:])
        np.testing.assert_array_equal(
            np.searchsorted(boundaries(xyz, groups), xyz[:, 1]), groups
        )

    def test_rotated_code(self):
        q = self.model.index[42].copy()
        xyz = points(self.model.decode(q))[0]
        hexcode, r = quantize(Rotation.from_rotvec([0, 0, 0.7]).as_matrix())
        strip, trace = apply(self.model, q, [], None, piece=1, rotation=hexcode)
        mask = partition(xyz) == 1
        self.assertEqual(trace["selected_points"], mask.sum())
        np.testing.assert_array_equal(
            unpack_rotation(bytes.fromhex(trace["rotation"])), r
        )
        for j in range(3):
            np.testing.assert_array_equal(
                strip[:, j * 128 : (j + 1) * 128], view(xyz @ r, j, mask)[0]
            )

    def test_budget(self):
        budget = Budget(self.model)
        q = self.model.index[47].astype(int)
        f = self.model.decode(q)
        choices = budget.choose_pair(f)
        a = q.copy()
        a[budget.busy] = choices[:, 0]
        rebuilt = budget.restore(a, choices[:, 1])
        np.testing.assert_allclose(rebuilt, f, atol=1e-5)
        a[budget.quiet] = choices[:, 1]
        expected = budget.reset(q, budget.quiet)
        np.testing.assert_allclose(
            budget.restore(a), self.model.decode(expected), atol=1e-5
        )

    def test_memory(self):
        m = Memory(self.model)
        xyz = np.random.default_rng(132).normal(0, 0.22, (435, 3))
        rot = Rotation.from_rotvec([0.6, -0.7, 1]).as_matrix()
        np.testing.assert_array_equal(fingerprint(xyz @ rot), fingerprint(xyz))
        q = self.model.index[902]
        data = m.write(q, xyz)
        self.assertEqual(len(data), 20)
        choices, sig = m.read(data)
        np.testing.assert_array_equal(choices[m.live], q[m.live])
        np.testing.assert_array_equal(sig, fingerprint(xyz))
        with self.assertRaises(ValueError):
            m.read(data[:-1])


if __name__ == "__main__":
    unittest.main()
