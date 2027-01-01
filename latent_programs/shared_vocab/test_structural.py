"""Counterfactual controls for the two independent structural searches."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from vocab_evidence.features import content_box

from .catalog import ROOT
from .frames import outline_encoding
from .observe import read_image
from .room_rules import Pieces
from .silhouettes import detect
from .structural_study import matches, predicted


def fixture(chair, person):
    gray = np.full((122, 160), 198, "u1")
    if chair:
        shape = [
            [14, 20],
            [21, 20],
            [41, 58],
            [77, 60],
            [78, 70],
            [54, 76],
            [52, 88],
            [34, 88],
            [35, 70],
        ]
        cv2.fillPoly(gray, [np.array(shape, "i4")], 48)
    if person:
        cv2.circle(gray, (111, 26), 7, 48, -1)
        shape = [
            [107, 31],
            [115, 31],
            [125, 38],
            [125, 58],
            [121, 68],
            [119, 111],
            [111, 111],
            [110, 79],
            [106, 111],
            [97, 111],
            [102, 67],
            [97, 48],
            [98, 36],
        ]
        cv2.fillPoly(gray, [np.array(shape, "i4")], 48)
    return gray


def run(gray):
    items = Pieces(
        np.rint(np.array(gray.shape[1::-1]) * 640 / max(gray.shape)).astype(int)
    )
    detect(gray, items)
    return items.rows


class StructuralTest(unittest.TestCase):
    def test_subtract_each_object(self):
        def roots(gray):
            rows = run(gray)
            self.assertTrue(all(t["uncertain"] and len(q) <= 12 for _, q, t in rows))
            return {p["role"]: q for p, q, _ in rows if "parent" not in p}

        self.assertFalse(roots(fixture(False, False)))
        for transform in (lambda x: x, lambda x: 255 - x, lambda x: x[:, ::-1]):
            both = roots(transform(fixture(True, True)))
            self.assertEqual(set(both), {"person", "chair"})
            for label in both:
                only = roots(transform(fixture(label == "chair", label == "person")))
                self.assertEqual(list(only), [label])
                np.testing.assert_allclose(both[label], only[label])

    def test_letterbox_only_on_matching_opposite_sides(self):
        rgb = np.zeros((64, 64, 3), "u1")
        rgb[:8] = [241, 237, 222]

        def box():
            return content_box(
                cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            )

        self.assertEqual(box(), [0, 0, 64, 64])
        rgb[-9:] = [241, 237, 222]
        self.assertEqual(box(), [0, 8, 64, 55])
        self.assertEqual(box(), content_box(rgb))

    def test_lookalikes(self):
        gray = fixture(False, False)
        for x in range(16, 154, 16):
            gray[18:104, x : x + 6] = 45
        self.assertEqual(run(gray), [])
        gray[:] = 198
        for x in (33, 88, 134):
            cv2.circle(gray, (x, 26), 10, 48, -1)
        self.assertEqual(run(gray), [])

    def test_masks_and_duplicate_predictions(self):
        row = {
            "pieces": [
                {"role": "person"},
                {"role": "person_head", "parent": 0},
                {"role": "leg", "parent": 0},
                {"role": "chair"},
            ],
            "source": {
                "content_box": [1, 1, 6, 5],
                "size": [7, 6],
                "measurements": {
                    f"/structure/pieces/{i}": {"rule": "control", "spans": [span]}
                    for i, span in enumerate(
                        [[2, 2, 5], [1, 3, 4], [3, 2, 3], [4, 1, 6]]
                    )
                },
            },
        }
        mask, _ = predicted(row, "person")[0]
        self.assertEqual(mask.shape, (4, 5))
        self.assertEqual(mask.sum(), 5)
        self.assertFalse(mask[-1].any())
        self.assertEqual(matches(np.array([[1.0], [0.8]])), 1)
        self.assertEqual(matches(np.array([[0.98, 0.5], [0.55, 0.49]])), 2)
        self.assertEqual(matches(np.empty((0, 2))), 0)

    @unittest.skipUnless(
        (ROOT / "cache/workstation/44138.jpg").exists(), "Local RGB example"
    )
    def test_partial_pose_is_independent(self):
        rgb = read_image(ROOT / "cache/workstation/44138.jpg")

        def roles(image):
            z, _ = outline_encoding(image, "v", rules=True)
            return {p.get("role") for p in z["structure"]["pieces"]}

        with patch("shared_vocab.silhouettes.chairs"):
            self.assertTrue({"person", "hand", "forearm"} <= roles(rgb))
            self.assertNotIn("chair", roles(rgb))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        found = roles(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
        self.assertIn("chair", found)
        self.assertNotIn("person", found)

    @unittest.skipUnless(
        (ROOT / "cache/inverse_frames/69768-frame.rgb.png").exists(),
        "Local development frames",
    )
    def test_supported_parts_in_monochrome(self):
        for uid, expected, other in [
            (69768, {"chair", "chair_back"}, "person"),
            (23163, {"chair", "chair_spindle"}, "person"),
            (54163, {"person", "person_head", "leg"}, "chair"),
        ]:
            rgb = read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")
            mono = cv2.cvtColor(
                cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB
            )

            def detected(im, names=expected | {other, "chair_slat"}):
                z, _ = outline_encoding(im, "v", rules=True)
                return [
                    (p.get("role"), p["outline"])
                    for p in z["structure"]["pieces"]
                    if p.get("role") in names
                ]

            parts = detected(rgb)
            self.assertEqual({r for r, _ in parts}, expected)
            if "chair_spindle" in expected:
                self.assertEqual(sum(r == "chair_spindle" for r, _ in parts), 5)
            self.assertEqual(parts, detected(mono))
