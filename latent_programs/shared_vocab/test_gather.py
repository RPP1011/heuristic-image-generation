"""Isolation, parent links and structural controls for the small-figure pass."""

import unittest

import numpy as np

from . import book_rows, distant_shape, gather_shape
from .coverage_study import combine
from .object_shapes import GATHER_RULE
from .room_rules import Pieces


def box(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


class GatherTest(unittest.TestCase):
    def test_flanks_end_at_shoulders_and_continue_below_torso(self):
        g = np.zeros((120, 160), "u1")
        g[38:58, 71:89] = 210
        self.assertIsNone(gather_shape.continuity(g, 80, 30, 10))
        g[58:84, 74:86] = 200
        self.assertIsNotNone(gather_shape.continuity(g, 80, 30, 10))
        self.assertIsNotNone(gather_shape.continuity(255 - g, 80, 30, 10))
        g[:30, 74:86] = 210
        self.assertIsNone(gather_shape.continuity(g, 80, 30, 10))

    def test_empty_and_thin(self):
        for size in [(20, 160), (160, 110)]:
            self.assertEqual(list(gather_shape.propose(np.zeros(size, "u1"))), [])

    def test_two_figures_and_repeated_claim(self):
        items = Pieces(np.array([640, 480]))

        def person(x):
            shapes = [
                ("person", box(x, 0.25, 0.09, 0.20)),
                ("person_head", box(x + 0.02, 0.18, 0.05, 0.07)),
                ("leg", box(x, 0.44, 0.04, 0.20)),
                ("leg", box(x + 0.05, 0.44, 0.04, 0.20)),
            ]
            return (5.7, shapes, {})

        distant_shape.append(items, [person(0.3)])
        self.assertEqual(
            distant_shape.append(items, [person(0.3), person(0.5)], rule=GATHER_RULE), 1
        )
        self.assertEqual(
            [p.get("parent") for p, _, _ in items.rows], [None, 0, 0, 0, None, 4, 4, 4]
        )
        self.assertEqual(items.rows[0][2]["rule"], GATHER_RULE)
        self.assertNotIn("fit", items.rows[0][0])

    def test_separate_shelves(self):
        rows = [
            (0.7, [("book_group", box(x, y, 20, 10))])
            for x in (5, 70)
            for y in (5, 25, 45)
        ]
        families = list(book_rows.group(rows))
        self.assertEqual(len(families), 2)
        for _, family in families:
            self.assertEqual(
                [r for r, _ in family], ["book_group", "book_row", "book_row"]
            )

    def test_suppress_duplicate_chair_as_a_unit(self):
        row = [{"role": "chair"}, box(30, 15, 21, 40), "chair"]
        test = {
            "before": [row],
            "tested": [
                row,
                [{"role": "seat", "parent": 0}, box(32, 39, 18, 5), "seat"],
            ],
        }
        self.assertEqual(combine(test, "after"), [row])
