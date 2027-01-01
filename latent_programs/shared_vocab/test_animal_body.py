"""Control face and torso position independently in gray scenes."""

import unittest

import cv2 as cv
import numpy as np

from .animal_body import propose


def subject(x, y, w, direction):
    frame = np.full((120, 160), 173, "u1")
    cv.ellipse(frame, (x, y), (int(0.38 * w), int(0.37 * w)), 0, 0, 360, 56, -1)
    if direction is not None:
        angle = np.deg2rad(direction)
        center = (
            round(x + 0.78 * w * np.cos(angle)),
            round(y + 0.78 * w * np.sin(angle)),
        )
        axes = (round(1.05 * w), round(0.51 * w))
        cv.ellipse(frame, center, axes, direction, 0, 360, 56, -1)
    return frame


class AnimalBodyTest(unittest.TestCase):
    def check_contour(self, frame, expected, x, y, w):
        polygon = propose(frame, x, y, w)
        self.assertIsNotNone(polygon)
        self.assertGreaterEqual(len(polygon), 3)
        self.assertLessEqual(len(polygon), 12)
        self.assertTrue(np.all((polygon >= 0) & (polygon < frame.shape[1::-1])))
        mask = cv.fillPoly(np.zeros_like(frame), [np.rint(polygon).astype("i4")], 1) > 0
        overlap = (mask & expected).sum() / (mask | expected).sum()
        self.assertGreater(overlap, 0.8)

    def test_multiple_orientations_and_polarities(self):
        for angle in [0, 45, 90, 135, 180, 270]:
            with self.subTest(angle=angle):
                frame = subject(80, 60, 36, angle)
                for image in [frame, 255 - frame]:
                    self.check_contour(image, frame == 56, 80, 60, 36)

    def test_truncated_at_side_or_bottom(self):
        for angle in [0, 45, 90]:
            frame = subject(95, 70, 44, angle)
            self.check_contour(frame, frame == 56, 95, 70, 44)

    def test_unattached_head_and_smooth_background(self):
        self.assertIsNone(propose(subject(95, 70, 44, None), 95, 70, 44))
        self.assertIsNone(propose(subject(80, 60, 36, None), 80, 60, 36))
        gradient = np.tile(np.arange(160, dtype="u1"), (120, 1))
        self.assertIsNone(propose(gradient, 80, 60, 40))

    def test_invalid_anchor(self):
        frame = subject(80, 60, 36, 0)
        for x, y, w in [(-1, 5, 30), (65, 130, 30), (20, 20, 0), (10, 5, 320)]:
            self.assertIsNone(propose(frame, x, y, w))
