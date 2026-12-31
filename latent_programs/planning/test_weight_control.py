import json
import unittest

import numpy as np

from planning import weight_control as control
from planning.model import Planner


class TestWeightControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Planner()

    def test_replay_ignores_subject_and_scores(self):
        p = control.compile_grid(self.model, "a giraffe", 0, width=2)
        expected = np.asarray(control.replay(self.model, p))
        restored = json.loads(
            json.dumps({k: p[k] for k in ("rgb5", "splits", "atoms")})
        )
        np.testing.assert_array_equal(control.replay(self.model, restored), expected)
        self.assertEqual(expected.shape, (256, 256, 3))
        self.assertEqual(len(p["prior"]["candidate_scores"]), 2)

    def test_fixed_layout_matching(self):
        a = control.compile_grid(self.model, "a giraffe", 0, 0)
        b = control.compile_grid(self.model, "a giraffe", 0, 0, width=3)
        c = control.compile_grid(self.model, "a giraffe", 0, 1)
        self.assertEqual(a["layouts"], c["layouts"])
        self.assertEqual(a["splits"], b["splits"])
        self.assertEqual(a["atoms"], b["atoms"])
        self.assertNotEqual(a["splits"], c["splits"])

    def test_reject_unknown_or_multiple(self):
        for text in ["something", "a horse and a giraffe"]:
            with self.assertRaises(ValueError):
                control.weights(text)
