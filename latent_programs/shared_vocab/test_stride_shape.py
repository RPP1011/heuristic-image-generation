"""Isolate part support, occlusion, and ownership in the person refinement pass."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import stride_shape
from .room_rules import Pieces


def anchor():
    body = np.array(
        [
            [47, 20],
            [41, 23],
            [40, 26],
            [40, 35],
            [40, 48],
            [60, 48],
            [60, 35],
            [60, 26],
            [59, 23],
            [53, 20],
        ],
        float,
    )
    head = np.array([[44.9, 9], [55.1, 9], [55.1, 21], [44.9, 21]])
    return body, head


def frame():
    body, head = anchor()
    items = Pieces(np.array([160, 120]))
    items.add("person", "fabric", body, "shoulders")
    items.add("person_head", "skin", head, "crown", 0)
    return items


class StrideTest(unittest.TestCase):
    def test_stop_at_crossbar_and_reject_flat_field(self):
        g = np.zeros((120, 160), "u1")
        body, head = anchor()
        self.assertIsNone(stride_shape.follow(g, body, head))
        self.assertIsNone(stride_shape.pair_for(g, body, head))
        for level in (59, 69, 75):
            cv2.rectangle(g, (40, 23), (60, level), 200, -1)
            cv2.rectangle(g, (0, level), (159, 119), 80, -1)
            for im in (g, 255 - g):
                q, report = stride_shape.follow(im, body, head)
                self.assertTrue(report["crossbar"])
                self.assertLessEqual(len(q), 12)
                self.assertAlmostEqual(q[:, 1].max(), level, delta=3)
                np.testing.assert_array_equal(q[:4], body[:4])
            g.fill(0)

    def test_two_legs_follow_foot_height_and_attach_once(self):
        for end in (76, 86, 97):
            g = np.zeros((120, 160), "u1")
            cv2.rectangle(g, (40, 23), (60, 48), 200, -1)
            for x in (45, 55):
                cv2.rectangle(g, (x - 3, 48), (x + 3, end), 170, -1)
            items = frame()
            self.assertEqual(stride_shape.refine(g, items), 1)
            self.assertEqual(stride_shape.refine(g, items), 0)
            self.assertEqual(len(items.rows), 4)
            for p, q, _ in items.rows[2:]:
                self.assertEqual((p["role"], p["parent"]), ("leg", 0))
                self.assertAlmostEqual(q[:, 1].max(), end, delta=1)
            g[:, 50:] = 0
            self.assertIsNone(stride_shape.pair_for(g, *anchor()))

    def test_only_remove_nested_unheaded_outline(self):
        items = frame()
        small = np.array([[42, 24], [48, 24], [48, 43], [42, 43]], float)
        items.add("person", "fabric", small, "narrow")
        items.add("person", "fabric", small + [45, 0], "narrow")
        self.assertEqual(stride_shape.redundant(items), {2})
        items.add("person_head", "skin", small - [0, 12], "second crown", 2)
        self.assertFalse(stride_shape.redundant(items))

    def test_second_scale_requires_independent_group(self):
        items = frame()
        gray = np.zeros((240, 320), "u1")

        def parts(dx):
            return [
                (role, (q + [dx, dx / 3]) / items.size)
                for role, q in zip(("person", "person_head"), anchor(), strict=True)
            ]

        # The third candidate is near the second but outside the scale
        # neighborhood of the only independently measured head.
        options = [(2.9, parts(dx), {}) for dx in (0, 65, 105)]
        self.assertTrue(
            stride_shape.group_support(items.rows, items.size, parts(65)[1][1])
        )
        self.assertFalse(
            stride_shape.group_support(items.rows, items.size, parts(0)[1][1])
        )
        self.assertFalse(stride_shape.group_support([], items.size, parts(65)[1][1]))
        with patch.object(stride_shape.outline_shape, "propose", return_value=options):
            self.assertEqual(stride_shape.distant(items, (gray, None, [])), 1)
        self.assertEqual(len(items.rows), 4)

    def test_legs_cannot_cover_a_second_head(self):
        body, head = anchor()
        near = head + [0, 41]
        legs = np.array([body + [0, 25], body + [18, 25]])
        self.assertFalse(stride_shape.crosses_head(legs, {0: near}, 0))
        self.assertTrue(stride_shape.crosses_head(legs, {0: head, 2: near}, 0))
        self.assertFalse(
            stride_shape.crosses_head(legs, {0: head, 2: near + [50, 0]}, 0)
        )

    def test_overlap_reorders_intact_families_only(self):
        items = frame()
        body, head = anchor()
        items.add("person", "fabric", body + [8, -5], "shoulders")
        items.add("person_head", "skin", head + [8, -5], "crown", 2)
        heads = {0: head, 2: head + [8, -5]}
        self.assertIs(
            stride_shape.overlapping_pairs(items.rows, {0}, heads), items.rows
        )
        rows = stride_shape.overlapping_pairs(items.rows, {0, 2}, heads)
        self.assertEqual([r[0].get("parent") for r in rows], [None, 0, None, 2])
        np.testing.assert_allclose(rows[1][1], heads[2])
        np.testing.assert_allclose(rows[3][1], heads[0])
        items.add("leg", "navy", body + [0, 25], "calf", 0)
        self.assertIs(
            stride_shape.overlapping_pairs(items.rows, {0, 2}, heads), items.rows
        )
