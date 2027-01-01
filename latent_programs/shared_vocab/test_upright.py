"""Geometry controls for ownership across person searches and measurement scales."""

import unittest
from unittest.mock import patch

import numpy as np

from . import contour_heads, distant_shape
from .object_shapes import DISTANT_RULE, OUTLINE_RULE, PROFILE_RULE, STANCE_RULE, layer
from .room_rules import Pieces


def rect(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


class ConnectedFigures(unittest.TestCase):
    def test_preserve_arms_above_neck_and_bound_polygon(self):
        body = np.array(
            [[10, 0], [14, 12], [19, 14], [18, 30], [2, 30], [1, 14], [6, 12]], float
        )
        trimmed = contour_heads.trim(body, 10, 5, 10)
        self.assertAlmostEqual(trimmed[:, 1].min(), 8.2)
        self.assertEqual(trimmed[:, 1].max(), 30)
        body[1] = [22, 1]
        np.testing.assert_array_equal(body, contour_heads.trim(body, 10, 5, 10))

    def test_one_crown_repeated_contours(self):
        items = Pieces(np.array([160, 120]))
        for x in (23, 24):
            items.add("person", "fabric", rect(x, 20, 22, 66), contour_heads.SILHOUETTE)
        with patch.object(
            contour_heads, "locate", return_value=(4.0, 34.0, 25.0, 10.0, 1.0)
        ):
            count = contour_heads.attach(np.zeros((120, 160), "u1"), items, [True])
        self.assertEqual(count, (1, 1))
        self.assertEqual(
            [p["role"] for p, _, _ in items.rows], ["person", "person_head"]
        )
        self.assertEqual(items.rows[1][0]["parent"], 0)

    def test_prior_articulated_head_prevents_duplicate(self):
        items = Pieces(np.array([160, 120]))
        items.add("person", "fabric", rect(20, 15, 24, 64), contour_heads.SILHOUETTE)
        items.add("person", "fabric", rect(22, 25, 22, 31), PROFILE_RULE)
        items.add("person_head", "skin", rect(28, 14, 10, 12), PROFILE_RULE, 1)
        with patch.object(
            contour_heads, "locate", return_value=(4.0, 33.0, 20.0, 10.0, 1.0)
        ):
            count = contour_heads.attach(np.zeros((120, 160), "u1"), items, [True])
        self.assertEqual(count, (0, 1))
        self.assertEqual(items.rows[1][0]["parent"], 0)
        self.assertEqual(items.rows[0][2]["rule"], PROFILE_RULE)

    def test_small_head_in_shirt_and_independent_neighbor(self):
        items = Pieces(np.array([160, 120]))
        items.add("person", "fabric", rect(45, 35, 55, 75), PROFILE_RULE)
        items.add("person_head", "skin", rect(60, 9, 25, 27), PROFILE_RULE, 0)

        def figure(x):
            parts = [
                ("person", rect(x, 61, 16, 15)),
                ("person_head", rect(x + 4, 52, 8, 9)),
                ("leg", rect(x, 76, 6, 24)),
                ("leg", rect(x + 9, 76, 6, 24)),
            ]
            return 5.4, [(name, poly / items.size) for name, poly in parts], {}

        self.assertEqual(distant_shape.append(items, [figure(67), figure(118)]), 1)
        self.assertEqual(items.rows[0][2]["rule"], DISTANT_RULE)
        self.assertEqual(items.rows[-1][0]["parent"], 4)
        self.assertEqual(distant_shape.append(items, [figure(118)]), 0)

    def test_no_interpolation_as_extra_evidence(self):
        with patch.object(
            distant_shape.profile_shape, "candidates", side_effect=AssertionError
        ):
            self.assertEqual(
                list(distant_shape.propose(np.zeros((160, 160), "u1"))), []
            )

    def test_multiple_clock_dials_veto_only_their_own_likely_pose(self):
        for rule in (STANCE_RULE, OUTLINE_RULE):
            with self.subTest(rule=rule):
                self.check_neighbors(rule)

    def check_neighbors(self, rule):
        rows = [({"role": "person"}, rect(x, 30, 50, 60), rule) for x in (30, 100)]
        rows.append(({"role": "person_head", "parent": 0}, rect(40, 10, 20, 22), rule))
        for x in [34, 63]:
            parent = len(rows)
            rows.append(({"role": "clock"}, rect(x, 35, 16, 30), "clock"))
            rows.append(
                (
                    {"role": "clock_face", "parent": parent},
                    rect(x + 1, 36, 14, 28),
                    "clock",
                )
            )
        self.assertEqual(len(layer(rows[:-2])), 5)
        kept = layer(rows)
        self.assertEqual(len(kept), 5)
        self.assertEqual(kept[0][1][0, 0], 100)
        self.assertEqual(kept[-1][0]["parent"], 3)


class DialReview(unittest.TestCase):
    def test_direction_wrap_and_one_credit_per_mark(self):
        from .audit_hands import direction_matches

        self.assertEqual(direction_matches([[0, 0]], [[1, 0]]), [])
        actual = direction_matches([[-1, 0.05], [-1, 0.3]], [[-1, -0.05]])
        self.assertEqual(len(actual), 1)
        self.assertEqual(actual[0][:2], (0, 0))
        self.assertEqual(direction_matches([[1, 0]], [[1, 0]], 90), [])

    def test_dial_ownership_before_direction(self):
        from .audit_hands import measure

        rows = [
            ({"role": "clock_face"}, rect(0, 0, 20, 20), "rule"),
            ({"role": "clock_face"}, rect(40, 0, 20, 20), "rule"),
            ({"role": "clock_hand", "parent": 0}, rect(10, 9, 8, 2), "rule"),
        ]
        marks = [[10, 10, []], [50, 10, [[58, 10]]]]
        counts = measure(rows, marks)["counts"]
        self.assertEqual(counts["pivots"], 2)
        self.assertEqual(counts["directions"], 0)
