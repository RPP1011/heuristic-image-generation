"""Geometric controls for front-facing range hypotheses."""

import unittest

import cv2 as cv
import numpy as np

from .oven_shape import propose


def _scene(
    width=40, aspect=0.75, controls=True, drawer=True, stripe=False, glass=False
):
    frame = np.full((135, 160), 180, np.uint8)
    x, y = 45, 58
    h = round(width * aspect)
    band = round(0.3 * width)
    frame[y : y + h, x : x + width] = 16
    if glass:
        dx, dy = round(0.2 * width), round(0.3 * h)
        frame[y + dy : y + h - dy, x + dx : x + width - dx] = 61
    frame[y - band - 9 : y - band, x : x + width] = 46
    if controls:
        for k in (0.2, 0.4, 0.6, 0.8):
            cv.circle(frame, (x + round(k * width), y - band // 2), 2, 58, -1)
    if drawer:
        ix = slice(None) if stripe else slice(x, x + width)
        frame[y + h + band : y + h + band + 8, ix] = 63
    return frame


class OvenShapeTest(unittest.TestCase):
    def test_casing_and_door(self):
        for width in (25, 40, 55):
            for aspect in (0.5, 0.75):
                original = _scene(width, aspect)
                for frame in (original, np.fliplr(original)):
                    with self.subTest(width=width, aspect=aspect):
                        proposals = list(propose(frame))
                        self.assertEqual(len(proposals), 1)
                        score, parts = proposals[0]
                        self.assertGreater(score, 0)
                        roles = ["oven", "oven_door"]
                        if aspect == 0.5:
                            roles.append("oven_window")
                        self.assertEqual([role for role, _ in parts], roles)
                        for _, poly in parts:
                            self.assertTrue((poly >= 0).all())
                            self.assertTrue((poly <= frame.shape[::-1]).all())
                        self.assertAlmostEqual(
                            np.ptp(parts[-1][1][:, 0]), width, delta=3
                        )
                        self.assertGreater(np.ptp(parts[0][1][:, 1]), width)

    def test_unrelated_rectangles(self):
        frames = [
            _scene(controls=False),
            _scene(drawer=False),
            _scene(stripe=True),
            _scene(aspect=0.22),
            np.zeros((107, 160), np.uint8),
        ]
        for index, frame in enumerate(frames):
            with self.subTest(index=index):
                self.assertFalse(list(propose(frame)))

    def test_occluder_between_aligned_sections(self):
        frame = _scene()
        frame[58:88, 90:112] = 16
        for image in (frame, np.fliplr(frame)):
            [(_, parts)] = propose(image)
            self.assertEqual(parts[-1][0], "oven_window")
            self.assertAlmostEqual(np.ptp(parts[-1][1][:, 0]), 66, delta=2)

        # A neighboring dark patch lacking the same top ledge is separate.
        frame[43:58, 90:112] = 16
        [(_, parts)] = propose(frame)
        self.assertEqual(parts[-1][0], "oven_door")
        self.assertAlmostEqual(np.ptp(parts[-1][1][:, 0]), 40, delta=3)

    def test_separate_glazing(self):
        frame = _scene(glass=True)
        [(_, parts)] = propose(frame)
        self.assertEqual(parts[-1][0], "oven_window")
        self.assertAlmostEqual(np.ptp(parts[-1][1][:, 0]), 24, delta=2)
        self.assertAlmostEqual(np.ptp(parts[-1][1][:, 1]), 12, delta=2)
