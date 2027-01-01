"""Upright silhouette measurements, movement, and false-positive controls."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from . import march_shape as march
from .pedestrian_shape import peaks_for
from .room_rules import search_frame


def upright(x, width):
    gray = np.full((110, 160), 40, "uint8")
    cv2.circle(gray, (x, 31), 5, 210, -1)
    cv2.rectangle(gray, (x - width, 37), (x + width, 62), 210, -1)
    cv2.rectangle(gray, (x - 6, 63), (x + 6, 95), 210, -1)
    return march.fit(gray, x, 95, 70, x, 31, 10)


class TestMarch(unittest.TestCase):
    def test_translation_and_vertex_budget(self):
        a, b = upright(75, 12), upright(95, 12)
        self.assertEqual([k for k, _ in a], ["person", "person_head"])
        for (name, first), (moved, second) in zip(a, b, strict=True):
            self.assertEqual(name, moved)
            self.assertLessEqual(len(first), 12)
            np.testing.assert_allclose(first + [20, 0], second)

    def test_shoulders_follow_the_outline(self):
        narrow, wide = (upright(75, width) for width in (7, 14))
        self.assertGreater(np.ptp(wide[0][1][:, 0]), np.ptp(narrow[0][1][:, 0]) + 5)
        np.testing.assert_array_equal(narrow[1][1], wide[1][1])

    def test_plain_wall_and_vertical_slats(self):
        for gap in (0, 3, 6, 9):
            gray = np.full((110, 160), 40, "uint8")
            if gap:
                gray[:, ::gap] = 210
            self.assertEqual(list(march.propose(gray, [(4.5, 75, 95, 70)])), [])

    def test_two_local_figures(self):
        photo = Path("cache/contours/97023.jpg")
        if not photo.exists():
            self.skipTest("Optional local photograph")
        gray = search_frame(cv2.imread(str(photo))[:, :, ::-1])
        rows = list(march.propose(gray, peaks_for(gray)))
        self.assertEqual(len(rows), 2)
        for _, parts, _ in rows:
            self.assertEqual([k for k, _ in parts], ["person", "person_head"])
            self.assertTrue(all(np.logical_and(q >= 0, q <= 1).all() for _, q in parts))


class TestStandingOverlap(unittest.TestCase):
    @staticmethod
    def pair(offset, rule):
        from types import SimpleNamespace

        from .overlap_shape import resolve

        def box(y, h):
            return np.array([[0, y], [8, y], [8, y + h], [0, y + h]])

        items = SimpleNamespace(
            rows=[
                ({"role": "person"}, box(2, 34), {"rule": rule}),
                ({"role": "person_head", "parent": 0}, box(0, 5), {}),
                ({"role": "person"}, box(6, 24), "profile"),
                ({"role": "person_head", "parent": 2}, box(offset, 5), "profile"),
                ({"role": "chair"}, box(18, 32), "chair"),
                ({"role": "chair_leg", "parent": 4}, box(32, 18), "chair"),
            ]
        )
        removed = resolve(items)
        return removed, items.rows

    def test_whole_body_can_disambiguate_a_duplicate(self):
        from .object_shapes import MARCH_RULE

        rejected, rows = self.pair(5, MARCH_RULE)
        self.assertEqual(rejected, {2: "same standing silhouette"})
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[-1][0]["parent"], 2)

    def test_different_rows_keep_both_heads(self):
        from .object_shapes import MARCH_RULE

        self.assertEqual(self.pair(15, MARCH_RULE)[0], {})
        self.assertEqual(self.pair(5, "profile")[0], {})
