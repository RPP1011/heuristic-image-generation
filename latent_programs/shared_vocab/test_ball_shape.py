"""Check that isolated hue or brightness alone cannot name a ball."""

import unittest

import cv2 as cv
import numpy as np

from .ball_shape import RULE, detect


def blank():
    return np.full((224, 320, 3), 48, dtype="u1")


def sphere(image, x, y, r, color=(206, 230, 61), slope=40, aspect=1):
    dy, dx = np.indices(image.shape[:2])
    v = (dy - y) / (r * aspect)
    u = (dx - x) / r
    mask = u * u + v * v <= 1
    image[mask] = np.clip(np.asarray(color) - slope * v[mask, None], 0, 255)
    return image


def run(image):
    return detect(cv.cvtColor(image, cv.COLOR_RGB2GRAY), image)


class BallTest(unittest.TestCase):
    def test_independent_balls_at_different_scales(self):
        frame = sphere(blank(), 75, 80, 5)
        sphere(frame, 201, 132, 10)
        for image in [frame, cv.flip(frame, 1)]:
            rows = run(image)
            self.assertEqual(len(rows), 2)
            centers = []
            for score, parts, rule, info in rows:
                self.assertEqual(rule, RULE)
                self.assertGreater(score, 0)
                self.assertLess(info["rim_scatter"], 0.14)
                ((role, q),) = parts
                self.assertEqual(role, "sports_ball")
                self.assertEqual(q.shape, (12, 2))
                self.assertTrue(np.all((q >= 0) & (q <= 1)))
                centers.append(q.mean(axis=0) * [320, 224])
            expected = np.array([[75.5, 80.5], [201.5, 132.5]])
            if image is not frame:
                expected[:, 0] = 320 - expected[:, 0]
            np.testing.assert_allclose(centers, expected, atol=0.6)

    def test_negative_controls(self):
        self.assertFalse(detect(np.zeros((64, 80), "u1")))
        for color in [(230, 220, 170), (255, 215, 5), (60, 246, 200), (223, 223, 223)]:
            self.assertFalse(run(sphere(blank(), 102, 123, 9, color=color)))
        for aspect in [0.35, 1.8]:
            self.assertFalse(run(sphere(blank(), 120, 104, 8, aspect=aspect)))
        signal = blank()
        signal[:, 95:131] = 21
        for y in (62, 93, 124):
            sphere(signal, 113, y, 9, slope=0)
        self.assertFalse(run(signal))
        merged = sphere(blank(), 85, 114, 9)
        merged[:, 83:91] = 221
        self.assertFalse(run(merged))
