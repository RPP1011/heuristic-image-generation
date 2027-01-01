"""Independent evidence, removal and reindexing in the human group search."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import group_shape as group
from .coverage_study import combine, contextualize
from .object_shapes import NEIGHBOR_RULE, PROFILE_RULE
from .room_rules import Pieces


def square(x, y, w=8):
    return np.array([[x, y], [x + w, y], [x + w, y + w], [x, y + w]], float)


class GroupShapeTest(unittest.TestCase):
    def setUp(self):
        self.g = np.zeros((108, 160), "u1")

    def test_ring_opens_at_neck(self):
        cv2.ellipse(self.g, (65, 45), (16, 18), 0, 0, 360, 185, -1)
        full = group.rim_strength(self.g, 65, 45, 32)
        self.g[45:90, 53:77] = 185
        opened = group.rim_strength(self.g, 65, 45, 32)
        self.assertGreater(full, 16)
        self.assertLess(opened, full * 0.25)

    def test_competing_direction_preserves_strong_limb_evidence(self):
        with (
            patch.object(group, "directions", return_value=[3, 3.7, 2, 2]),
            patch.object(
                group.profile_shape, "directional_fit", return_value=(3.5, 41, 42, 10)
            ),
            patch.object(group, "votes", return_value=np.ones(2)),
        ):
            test = group.inspect(self.g, 41, 42, 10, False)
            self.assertEqual(test["reject"], "competing direction")
            self.assertFalse(test["anchor"])
            self.assertIsNone(group.inspect(self.g, 41, 42, 10, True)["reject"])

    def test_neighbor_distance_is_scale_free(self):
        for k in [1, 1.5, 3]:
            dist = list(
                group.neighbors(45 * k, 31 * k, 10 * k, [(15 * k, 31 * k, 10 * k)])
            )
            self.assertAlmostEqual(dist[0], 0.165)
        self.assertFalse(list(group.neighbors(45, 31, 10, [(15, 31, 4), (41, 80, 10)])))

    def test_keep_all_descendants_when_another_family_is_rejected(self):
        record = {
            "size": [160, 108],
            "before": [
                [{"role": "person"}, square(5, 8), PROFILE_RULE],
                [{"role": "person_head", "parent": 0}, square(5, 2), PROFILE_RULE],
                [{"role": "leg", "parent": 0}, square(5, 16), PROFILE_RULE],
                [{"role": "cat"}, square(130, 81), "other"],
                [{"role": "cat_head", "parent": 3}, square(130, 72), "other"],
                [{"role": "ear", "parent": 4}, square(131, 71, 3), "other"],
            ],
            "tested": [],
        }
        with patch.object(
            group, "inspect", return_value={"reject": "closed rim", "anchor": False}
        ):
            r = contextualize(record, self.g)
        current = combine(r, "after")
        self.assertEqual([p.get("parent") for p, _, _ in current], [None, 0, 1])
        self.assertEqual([p["role"] for p, _, _ in current], ["cat", "cat_head", "ear"])
        self.assertEqual(len(combine(r, "before")), 6)
        self.assertEqual(len(combine(r, "all_candidates")), 6)

    def test_no_chaining_or_duplicate(self):
        items = Pieces(np.array([640, 432]))
        items.add("person", "fabric", square(60, 100, 100), PROFILE_RULE)
        items.add("person_head", "skin", square(90, 65, 40), PROFILE_RULE, 0)
        shapes = [("person", square(80, 32, 18)), ("person_head", square(86, 24))]
        with (
            patch.object(
                group, "inspect", return_value={"reject": None, "anchor": True}
            ),
            patch.object(
                group, "additional", return_value=[(4.2, shapes, {}), (4.0, shapes, {})]
            ) as add,
        ):
            report = group.reconsider(self.g, items)
        self.assertEqual(report["added"], 1)
        self.assertEqual(add.call_count, 1)
        self.assertEqual(len(add.call_args.args[1]), 1)
        self.assertEqual(
            [t["rule"] for _, _, t in items.rows],
            [NEIGHBOR_RULE] * 2 + [PROFILE_RULE] * 2,
        )
        self.assertEqual(
            [p.get("parent") for p, _, _ in items.rows], [None, 0, None, 2]
        )

    def test_geometry_without_pixels_cannot_invent_neighbors(self):
        self.assertFalse(list(group.additional(self.g, [(22, 32, 12)], [(22, 32, 12)])))
        neutral = (4.3, 31, 31, 12, np.zeros((13, 13, 8)))
        self.assertFalse(list(group.paired(self.g, [neutral, neutral])))

    def test_single_peak_support(self):
        # A full-length profile requires leg support. Only a person truncated
        # by the bottom of the frame can pass without such evidence.
        self.assertTrue(group.single_support(4.84, True, 0.25, 6))
        self.assertFalse(group.single_support(4.84, False, 0.10, 6))
        self.assertTrue(group.single_support(4.84, False, 0.10, 4))
        self.assertFalse(group.single_support(4.75, True, 0.26, 6))
        self.assertFalse(group.single_support(5.2, False, 0.21, 10))

    def test_single_candidate_enters_its_own_search(self):
        peak = (4.3, 31, 31, 12, np.zeros((13, 13, 8)))
        shapes = [("person", square(80, 32, 18)), ("person_head", square(86, 24))]
        with patch.object(
            group, "additional", return_value=[(4.92, shapes, {"has_stance": False})]
        ) as standalone:
            items = Pieces(np.array([640, 432]))
            report = group.reconsider(self.g, items, peaks=[peak])
        self.assertEqual(report["added"], 1)
        self.assertTrue(standalone.call_args.kwargs["independent"])
        self.assertEqual(items.rows[1][0]["parent"], 0)
        self.assertTrue(all(t["rule"] == group.STANCE_RULE for _, _, t in items.rows))

    def test_pair_and_independent_search_have_different_budgets(self):
        peaks = [(4.3, i * 20, 31, 12, np.zeros((13, 13, 8))) for i in range(7)]
        with (
            patch.object(group, "paired", return_value=[]) as pair,
            patch.object(group, "additional", return_value=[]) as single,
        ):
            list(group.unassisted(self.g, peaks))
        self.assertEqual(len(pair.call_args.args[1]), 5)
        self.assertEqual(len(single.call_args.kwargs["unanchored"]), len(peaks))
