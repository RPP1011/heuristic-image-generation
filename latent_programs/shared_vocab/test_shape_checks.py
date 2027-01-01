"""Independent controls for the checks applied after shape proposal generation."""

import json
import unittest

import cv2
import numpy as np

from .room_rules import Pieces
from .shape_checks import chair, profile, shoulder_support, upper_body, verify


def box(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


class ShapeChecksTest(unittest.TestCase):
    def test_filter_remaps_parents_after_removing_a_family(self):
        items = Pieces(np.array([640, 480]))
        items.add(None, "panel", box(10, 10, 20, 12), "prior frame")
        rejected = items.add("person", "fabric", box(120, 20, 60, 240), "straight post")
        limb = items.add("leg", "fabric", box(121, 240, 25, 30), "leg", rejected)
        items.add("foot", "fabric", box(117, 270, 35, 12), "foot", limb)
        parent = items.add("chair", "wood", box(360, 240, 160, 120), "seat")
        rail = items.add("armrest", "wood", box(380, 245, 120, 40), "rail", parent)
        items.add("chair_slat", "wood", box(425, 240, 20, 60), "attachment", rail)
        result = verify(np.zeros((120, 160), "u1"), items, 1)
        self.assertEqual([r["accepted"] for r in result], [False, True])
        self.assertEqual(
            [p.get("role") for p, _, _ in items.rows],
            [None, "chair", "armrest", "chair_slat"],
        )
        self.assertEqual(
            [p.get("parent") for p, _, _ in items.rows], [None, None, 1, 2]
        )
        json.dumps(result, allow_nan=False)

    def test_uniform_ramp_is_not_a_shoulder_edge(self):
        sides = np.array(
            [[[x, y] for y in (8, 16, 24, 32, 40)] for x in (35, 65)], float
        )
        ramp = np.tile(np.arange(100, dtype="f") * 2, (50, 1))
        np.testing.assert_array_equal(shoulder_support(ramp, sides, 20), [0, 0])
        # A vertical stripe bounded by these same two lines has a peak on
        # both sides, in either contrast polarity.
        stripe = np.zeros_like(ramp)
        stripe[:, 35:65] = 200
        for image in (stripe, 255 - stripe):
            np.testing.assert_array_equal(shoulder_support(image, sides, 20), [1, 1])

    def test_falling_contrast_has_no_unsigned_wraparound(self):
        sides = np.array(
            [[[x, y] for y in (8, 16, 24, 32, 40)] for x in (35, 65)], float
        )
        # The edge changes by just three levels. Subtracting uint8 gives 253.
        stripe = np.full((50, 100), 150, "u1")
        stripe[:, 35:65] -= 3
        for frame in [stripe, 255 - stripe]:
            np.testing.assert_array_equal(shoulder_support(frame, sides, 20), [0, 0])
        rng = np.random.default_rng(87)
        gray = rng.integers(0, 256, (50, 100), dtype="u1")
        np.testing.assert_array_equal(
            shoulder_support(gray, sides, 20),
            shoulder_support(gray.astype("f"), sides, 20),
        )
        np.testing.assert_array_equal(
            shoulder_support(gray, sides, 20), shoulder_support(255 - gray, sides, 20)
        )

    def test_panel_needs_a_bounded_broad_armrest(self):
        panel = box(12, 31, 60, 55)
        for scale in [1, 4]:
            for rail, expected in [
                (box(20, 36, 36, 12), True),
                (box(20, 36, 36, 3), False),
                (box(12, 36, 36, 12), False),
            ]:
                with self.subTest(scale=scale, rail=rail):
                    self.assertEqual(
                        chair(panel * scale, {"armrest": rail * scale})[0], expected
                    )
        self.assertTrue(chair(panel, {"chair_back": box(12, 13, 19, 18)})[0])
        self.assertFalse(chair(panel, {"chair_back": box(12, 13, 56, 18)})[0])

    def test_narrow_profile_needs_split_stance(self):
        gray = np.zeros((100, 100), "u1")
        torso = [[44, 10], [56, 10], [62, 28], [59, 63], [59, 93]]
        left = [[41, 93], [41, 63], [38, 28]]
        self.assertFalse(profile(gray, np.array(torso + left))[0])
        split = [[53, 93], [50, 61], [47, 93]]
        self.assertTrue(profile(gray, np.array(torso + split + left))[0])

    def test_head_detail_and_bilateral_support_are_independent(self):
        body = np.array(
            [
                [71, 49],
                [55, 55],
                [49, 67],
                [50, 88],
                [56, 110],
                [104, 110],
                [110, 88],
                [111, 67],
                [105, 55],
                [89, 49],
            ],
            float,
        )
        head = box(65, 16, 30, 30)
        gray = np.full((128, 160), 190, "u1")
        cv2.fillPoly(gray, [body.astype("i4")], 45)
        cv2.circle(gray, (80, 31), 15, 55, -1)
        self.assertFalse(upper_body(gray, body, head, "closed")[0])
        for x, y in [(74, 28), (86, 28), (80, 35)]:
            cv2.circle(gray, (x, y), 3, 155, -1)
        for sample in [gray, 255 - gray]:
            self.assertTrue(upper_body(sample, body, head, "closed")[0])
            self.assertTrue(upper_body(sample, body, head, "cropped")[0])
        gray[48:, :80] = 45
        self.assertFalse(upper_body(gray, body, head, "cropped")[0])
