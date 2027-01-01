"""Regression tests for learned confirmation of uncertain seat geometry."""

import unittest

import numpy as np

from . import chair_context as context
from .context_rules import learn


def piece(role, parent=None):
    a = {"role": role}
    if parent is not None:
        a["parent"] = parent
    return a, np.array([[0, 1], [2, 3], [4, 5]]), "observation"


class CheckChair(unittest.TestCase):
    def test_learned_counts_and_external_evidence(self):
        rows = [
            {"plane": p, "posts": n}
            for p, n in [(0, 1), (1, 1), (0, 4), (0, 8), (0, 5)]
        ]
        self.assertEqual(
            learn(rows, [False, True, False, True, True]), [("plane", 1), ("posts", 5)]
        )
        with self.assertRaises(ValueError):
            learn(rows, [True] * 5)

    def test_unsupported_pair_removal_preserves_other_owners(self):
        rows = [
            piece("chair"),
            piece("chair_back", 0),
            piece("chair_slat", 1),
            piece("person"),
            piece("person_head", 3),
        ]
        result = context.refine(rows)
        self.assertEqual([a["role"] for a, _, _ in result], ["person", "person_head"])
        self.assertEqual(result[1][0]["parent"], 0)
        self.assertEqual(rows[4][0]["parent"], 3)

    def test_repeat_only_on_distinct_attached_parts(self):
        rows = [piece("chair"), *[piece("chair_slat", 0) for _ in range(4)]]
        self.assertEqual(context.refine(rows), [])
        rows.append(piece("chair_slat", 0))
        self.assertIs(context.refine(rows), rows)
        loose = [piece("chair"), *[piece("chair_slat") for _ in range(6)]]
        self.assertEqual(len(context.refine(loose)), 6)

    def test_support_without_occupant(self):
        rows = [piece("chair"), piece("armrest", 0), piece("desk")]
        self.assertIs(context.refine(rows), rows)
        rows = [piece("chair"), piece("chair")]
        self.assertIs(context.refine(rows), rows)
        self.assertEqual(context.refine([]), [])
