"""Small independent checks for address continuity, scoring and stored edits."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .local import FILE, Local
from .persist import alternatives, refresh
from .persist_audit import oracle
from .persist_eval import consistency, questions, selections, shift
from .range_program import decode, encode
from .range_words import unpack
from .rotate_data import shell
from .test_local import SHARED


class TestPersistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FILE) as w:
            cls.model = Local(w)
        cls.xyz, cls.ids = decode(cls.model, SHARED)

    def test_idempotent_observation(self):
        obs = shell(self.xyz)
        raw, _ = encode(self.model, obs)
        updated, order, trace = refresh(self.model, raw, obs)
        self.assertEqual(raw, updated)
        np.testing.assert_array_equal(order, np.arange(5))
        self.assertEqual(sum(trace["counts"]), len(obs))

    def test_missing(self):
        obs = shell(self.xyz[self.ids != 0])
        raw, order, trace = refresh(self.model, SHARED, obs)
        self.assertEqual(trace["counts"][0], 0)
        old = unpack(SHARED)[0]
        new = unpack(raw)[0]
        np.testing.assert_array_equal(old[0], new[trace["old_to_new"][0]])
        np.testing.assert_array_equal(order[trace["old_to_new"]], np.arange(5))

    def test_known_association(self):
        sets, bands, _ = alternatives(self.model, SHARED, SHARED)
        sets["refresh"] = sets["replay"]
        choices = selections(sets, bands, 4)
        for method, (xyz, mask) in choices.items():
            if method not in ("height", "nearby"):
                np.testing.assert_array_equal(mask, self.ids == 0)
        self.assertEqual(choices["nearby"][1].sum(), choices["refresh"][1].sum())

    def test_components(self):
        x = np.repeat(np.array([[0.0, 0.0, 0.0], [0.0, 0.24, 0.0]]), 24, axis=0)
        y = np.ones(len(x), int)
        tests, multiple = questions(x, x, y, y)
        self.assertTrue(multiple)
        self.assertEqual(len(tests), 2)
        self.assertEqual(len(questions(x, x, y, y, False)[0]), 1)
        self.assertFalse(questions(x, x, y, 1 - y)[0])

    def test_shift_before_pose(self):
        r = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        out = shift(self.xyz, self.ids == 1, 0.125, r)
        delta = (out - self.xyz @ r) @ r.T
        np.testing.assert_allclose(delta[:, 1:], 0, atol=1e-15)
        np.testing.assert_allclose(delta[:, 0], 0.125 * (self.ids == 1), atol=1e-15)

    def test_oracle(self):
        groups = np.repeat(np.arange(5), 10)
        target = (groups == 0) | (groups == 3)
        record = oracle(groups, target, 1)
        self.assertEqual(record["mask"], 9)
        self.assertEqual(record["clicked"], 0)
        self.assertEqual(record["single"], 0.5)
        self.assertEqual(record["union"], 1)

    def test_unmatched(self):
        self.assertAlmostEqual(
            consistency(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])), 0.25
        )
