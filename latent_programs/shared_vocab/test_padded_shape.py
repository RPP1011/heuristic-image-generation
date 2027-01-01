"""Structural and omission controls for the pedestal chair detector."""

import unittest

import cv2 as cv
import numpy as np

from .padded_shape import propose


def render(radius, back=True, pad=True, post=True, arms=True, casters=True, dx=0, dy=0):
    g = np.full((123, 160), 174, "u1")

    def xy(u, v):
        return round(74 + dx + u * radius), round(85 + dy + v * radius)

    if post:
        cv.line(g, xy(0, -1), xy(0, 0), 32, round(0.16 * radius))
    if pad:
        cv.rectangle(g, xy(-0.9, -1.55), xy(0.9, -1), 32, -1)
    if back:
        cv.rectangle(g, xy(0.25, -2.8), xy(0.8, -1.55), 32, -1)
    for side in [-1, 1]:
        if arms:
            cv.line(g, xy(0, 0), xy(side * 0.9, 0.32), 32, max(1, round(0.10 * radius)))
        if casters:
            cv.line(g, xy(side * 0.9, 0.32), xy(side * 0.9, 0.5), 32, 2)
            cv.circle(g, xy(side * 0.9, 0.5), round(0.11 * radius), 32, -1)
    return g


class PaddedShape(unittest.TestCase):
    def test_empty_swivel_chair(self):
        for radius in (14, 19, 26):
            frame = render(radius, dx=6, dy=5)
            for g in (frame, frame[:, ::-1]):
                with self.subTest(radius=radius):
                    [(score, parts)] = propose(g)
                    self.assertGreater(score, 0)
                    names = [name for name, _ in parts]
                    self.assertEqual(names[0], "chair")
                    self.assertEqual(names.count("caster"), 2)
                    self.assertEqual(names.count("chair_leg"), 3)
                    self.assertEqual(names.count("chair_back"), 1)
                    for _, points in parts:
                        self.assertTrue(3 <= len(points) <= 12)
                        self.assertTrue(np.all(points >= 0))
                        self.assertTrue(np.all(points <= g.shape[1::-1]))
                        self.assertGreater(cv.contourArea(points.astype("f")), 0)

    def test_cushion_without_visible_back(self):
        [(_, parts)] = propose(render(19, back=False))
        self.assertNotIn("chair_back", [name for name, _ in parts])

    def test_missing_support(self):
        for name in ("pad", "post", "arms", "casters"):
            with self.subTest(missing=name):
                self.assertFalse(list(propose(render(19, **{name: False}))))

    def test_multiple_independent_pedestals(self):
        frame = np.minimum(render(14, dx=-35), render(19, dx=40))
        centers = sorted(parts[0][1][:, 0].mean() for _, parts in propose(frame))
        np.testing.assert_allclose(centers, [39, 114], atol=3)

    def test_blank(self):
        for shape in ((120, 160), (160, 97), (28, 160)):
            self.assertFalse(list(propose(np.full(shape, 128, "u1"))))
