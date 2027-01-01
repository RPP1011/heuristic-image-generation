"""Controls for proximity, scale, alternative views and overlapping families."""

import unittest
from unittest.mock import patch

import numpy as np

from . import fellow_shape as fellow
from .object_shapes import FELLOW_RULE, FLANK_RULE, layer
from .room_rules import Pieces


def head(x=34, y=28, d=10):
    return np.array(
        [[-0.51, -0.61], [0.51, -0.61], [0.51, 0.61], [-0.51, 0.61]]
    ) * d + [x, y]


class CompanionTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((80, 130), dtype="u1")

    def test_neighbor_refuses_same_far_small_or_vertically_displaced_heads(self):
        q = head()
        self.assertIsNone(fellow.neighbor(34, 28, 10, [q]))
        self.assertIsNone(fellow.neighbor(34, 28, 10, []))
        for x, y, d in [(220, 30, 10), (72, 45, 10), (72, 30, 5), (72, 30, 25)]:
            self.assertIsNone(fellow.neighbor(x, y, d, [q]))
        expected = fellow.neighbor(70, 24, 10, [q])
        self.assertIsNotNone(expected)
        np.testing.assert_allclose(expected[1:], [3.6, 0.4, 0], atol=1e-12)
        np.testing.assert_allclose(fellow.neighbor(140, 48, 20, [q * 2]), expected)

    def test_missing_scale_does_not_suppress_a_detection(self):
        for scores, drop in [([-2, None], False), ([-3, 1], False), ([-2, -2], True)]:
            with patch.object(fellow, "bracket", return_value=scores):
                self.assertEqual(fellow.inconsistent(self.im, head()), drop)

    def test_quarter_turns_retain_the_same_source_point(self):
        self.im[25, 60] = 231

        def sample(image, x, y, d):
            self.assertEqual(image[y, x], 231)
            return -3.0

        with (
            patch.object(fellow, "bracket", return_value=(2.0, 2.0)),
            patch.object(fellow, "centered", side_effect=sample) as turns,
        ):
            self.assertIsNotNone(fellow.upright(self.im, 60, 25, 10, 2.0))
            self.assertEqual(turns.call_count, 3)

    def test_competing_axis_and_incomplete_scales(self):
        for scores in [[2, 2, 0, 2, 0], [2, 2, -3, None, -3], [None, 1], [0.2, 0.3]]:
            with patch.object(fellow, "centered", side_effect=scores):
                self.assertIsNone(fellow.upright(self.im, 60, 25, 10, 1.65))

    def test_empty_scene_cannot_spawn_a_group(self):
        items = Pieces(np.array([130, 80]))
        with patch.object(fellow.profile_shape, "candidates") as scan:
            self.assertEqual(fellow.extend(self.im, items), 0)
            scan.assert_not_called()

    def test_depth_keeps_established_head_above_new_neighbor(self):
        items = Pieces(np.array([130, 80]))
        for rule in [FLANK_RULE, FELLOW_RULE]:
            owner = len(items.rows)
            items.add("person", "fabric", head(y=44, d=24), rule)
            items.add("person_head", "skin", head(), rule, owner)
        items.add("floor", "wood", head(y=62, d=30), "base")
        rows = layer(items.rows)
        self.assertEqual(
            [t["rule"] for p, q, t in rows],
            ["base", FELLOW_RULE, FELLOW_RULE, FLANK_RULE, FLANK_RULE],
        )
        self.assertEqual(
            [p.get("parent") for p, q, t in rows], [None, None, 1, None, 3]
        )
