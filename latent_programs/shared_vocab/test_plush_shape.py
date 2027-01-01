"""Geometric controls for the toy face and round ear search."""

import unittest

import cv2 as cv
import numpy as np

from .plush_shape import propose


def _scene(d=20, *, buttons=False, eyes=(-1, 1), ears=(-1, 1), nose=True):
    gray = np.full((150, 160), 40, "u1")

    def oval(x, y, w, h, color):
        center = (round(80 + d * x), round(47 + d * y))
        axes = (round(d * w), round(d * h))
        cv.ellipse(gray, center, axes, 0, 0, 360, color, -1)

    oval(0, 2.5, 1.9, 2.1, 165)
    oval(0, 0, 1.55, 1.3, 210)
    for side in ears:
        oval(side * 1.32, -1.21, 0.56, 0.56, 210)
    for side in eyes:
        radius = 0.28 if buttons else 0.11
        oval(side * 0.5, 0, radius, radius, 35)
    if nose:
        oval(0, 0.5, 0.23, 0.18, 35)
    return cv.GaussianBlur(gray, (3, 3), 0.7)


class PlushShapeTest(unittest.TestCase):
    def test_eye_nose_triangle(self):
        for d in (12, 16, 20):
            gray = _scene(d)
            for g in (gray, np.fliplr(gray), cv.convertScaleAbs(gray, alpha=0.8)):
                with self.subTest(d=d):
                    [(score, parts)] = propose(g)
                    self.assertTrue(0 < score <= 1)
                    self.assertEqual(
                        [p[0] for p in parts],
                        ["teddy_bear", "bear_head", "ear", "ear", "eye", "eye", "nose"],
                    )
                    for _, poly, parent in parts[2:]:
                        self.assertEqual(parent, 1)
                        self.assertTrue(3 <= len(poly) <= 12)
                        self.assertTrue((poly >= 0).all())
                        self.assertTrue((poly <= g.shape[::-1]).all())
                    left, right, tip = [q.mean(0) for _, q, _ in parts[-3:]]
                    self.assertAlmostEqual(right[0] - left[0], d, delta=1)
                    self.assertAlmostEqual(tip[1] - left[1], d / 2, delta=1)

    def test_inverted_button_eyes(self):
        gray = _scene(buttons=True, nose=False)
        for frame, direction in ((gray, 1), (np.rot90(gray, 2), -1)):
            [(_, parts)] = propose(frame)
            self.assertEqual(len(parts), 6)
            body, head, a, b = [p[1][:, 1].mean() for p in parts[:4]]
            self.assertGreater(direction * (body - head), 20)
            for ear in (a, b):
                self.assertGreater(direction * (head - ear), 10)

    def test_missing_parts(self):
        for buttons in (True, False):
            for option in ({"eyes": (1,)}, {"ears": (-1,)}, {"ears": ()}):
                with self.subTest(buttons=buttons, removed=option):
                    self.assertFalse(
                        list(
                            propose(_scene(buttons=buttons, nose=not buttons, **option))
                        )
                    )
        self.assertFalse(list(propose(_scene(nose=False))))
        self.assertFalse(list(propose(np.zeros((120, 160), "u1"))))
