"""Counterfactual controls for constructing a child from a parent outline."""

import unittest

import numpy as np

from . import child_grammar as cg


class MissingFaceTest(unittest.TestCase):
    def setUp(self):
        self.parent = np.array(
            [[10, 10], [90, 10], [90, 60], [99, 85], [1, 85], [10, 60]], float
        )
        self.child = np.array([[15, 15], [85, 15], [85, 55], [15, 55]], float)
        self.examples = [
            (self.parent * t + [6, 2], self.child * t + [6, 2]) for t in (0.6, 0.8, 1.2)
        ]
        self.rules = cg.learn(self.examples)

    def test_hinge_indices_and_changed_deck(self):
        self.assertEqual(self.rules[6].corners, (0, 1, 2, 5))
        predicted = cg.construct(self.parent, self.rules)
        np.testing.assert_allclose(predicted, self.child, atol=0.12)
        altered = self.parent.copy()
        altered[3:5, 1] += 20
        np.testing.assert_allclose(cg.construct(altered, self.rules), predicted)
        self.assertFalse(cg.learn(self.examples[:2]))
        self.assertFalse(cg.learn(self.examples + [(self.parent, self.child[::-1])]))

    def test_unobserved_parent_abstention_and_idempotence(self):
        gray = np.zeros((100, 100), "u1")
        rows = [({"role": "laptop", "form": "metal"}, self.parent, "frame")]
        self.assertEqual(len(cg.attach(rows, gray, self.rules)), 1)
        gray[15:55, 15:85] = 180
        added = cg.attach(rows, gray, self.rules)
        self.assertEqual(len(added), 2)
        self.assertEqual(added[1][0]["parent"], 0)
        self.assertEqual(len(cg.attach(added, gray, self.rules)), 2)
        self.assertIsNone(cg.construct(self.parent[:4], self.rules))
        self.assertEqual(len(rows), 1)

    def test_border_gate_uses_raw_double_transition(self):
        q = np.array([[20, 20], [80, 20], [80, 60], [20, 60]], float)
        gray = np.full((90, 100), 175, "u1")
        gray[20:60, 20:80] = 20
        gray[23:57, 23:77] = 190
        gate = cg.limits([(gray, q)])
        self.assertGreater(gate[-1], 0.5)
        self.assertLess(cg.border(np.zeros_like(gray), q)[1], gate[-1])
        self.assertIsNone(cg.proposal(gray, self.parent, self.rules, gate))
