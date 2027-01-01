"""Ablate geometric evidence and confirm that scene colors are unnecessary."""

import unittest

import cv2 as cv
import numpy as np

from vocab_evidence.features import unpad

from .catalog import ROOT
from .observe import read_image
from .upper_shape import propose


def portrait(*, head=True, torso=True):
    gray = np.full((130, 146), 170, "u1")
    if head:
        cv.ellipse(gray, (70, 29), (12, 14), 0, 0, 360, 46, -1)
        cv.ellipse(gray, (70, 34), (8, 9), 0, 0, 360, 95, -1)
    if torso:
        path = [
            [63, 39],
            [49, 46],
            [46, 53],
            [46, 75],
            [49, 102],
            [89, 102],
            [92, 75],
            [92, 53],
            [89, 46],
            [77, 39],
        ]
        cv.fillPoly(gray, [np.array(path, "i4")], 40)
        cv.line(gray, (70, 45), (70, 102), 117, 3)
    return gray


class UpperShapeTest(unittest.TestCase):
    def test_head_and_shoulders(self):
        self.assertFalse(list(propose(portrait(head=False))))
        self.assertFalse(list(propose(portrait(torso=False))))
        gray = portrait()
        for image in [gray, 255 - gray, gray[:, ::-1]]:
            top = list(propose(image))
            self.assertTrue(top)
            _, parts = top[0]
            self.assertEqual([r for r, _ in parts[:2]], ["person", "person_head"])
            center = parts[1][1].mean(0)
            np.testing.assert_allclose(center, [72, 29], atol=7)
            for _, points in parts:
                self.assertLessEqual(len(points), 12)
                self.assertTrue(np.all((points >= 0) & (points <= image.shape[1::-1])))

    def test_parallel_edges_and_gradient(self):
        gradient = np.tile(np.arange(160, dtype="u1"), (120, 1))
        self.assertFalse(list(propose(gradient)))
        gradient[:, ::9] = 240
        self.assertFalse(list(propose(gradient)))

    @unittest.skipUnless(
        (ROOT / "cache/inverse_frames/47684-frame.rgb.png").exists(),
        "Local development frames",
    )
    def test_standing_and_partially_visible(self):
        for uid, expected in [
            (47684, ["person", "person_head", "leg", "leg"]),
            (9057, ["person", "person_head"]),
        ]:
            rgb = unpad(read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png"))
            gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
            for image in [gray, 255 - gray, gray[:, ::-1]]:
                _, parts = next(propose(image))
                self.assertEqual([role for role, _ in parts], expected)
