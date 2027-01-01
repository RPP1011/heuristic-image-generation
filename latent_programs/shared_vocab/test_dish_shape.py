"""Hold the projected lip fixed and vary the evidence around it."""

import unittest

import cv2 as cv
import numpy as np

from .dish_shape import combined, propose


def dish(x=80, radius=44, k=0.68, lip=0.08, visibility="both", seed=462):
    y, u = np.mgrid[0:122, 0:160].astype("f")
    y -= 56
    u -= x
    distance = np.hypot(u, y / k) / radius
    inside = distance < 1 - lip
    rim = distance <= 1
    image = np.where(distance < 1 + 0.22 * (y > 0), 74, 33)
    if visibility == "none":
        rim = inside
    if visibility == "front":
        rim = rim & (y >= 0)
    if visibility == "back":
        rim = rim & (y <= 0)
    image = np.where(rim, 229, image)
    content = cv.GaussianBlur(
        np.random.default_rng(seed).uniform(0, 215, size=image.shape).astype("f"),
        (3, 3),
        0.75,
    )
    if visibility == "plain":
        content = 120
    return np.where(inside, content, image).astype("u1")


class DishTest(unittest.TestCase):
    def test_opening_and_interior(self):
        for x, r in [(37, 24), (95, 35), (80, 46)]:
            with self.subTest(position=x, radius=r):
                frame = dish(x, r)
                ((score, parts),) = propose(frame)
                self.assertGreater(score, 0)
                self.assertEqual(
                    [name for name, *_ in parts], ["bowl", "bowl_rim", "bowl_interior"]
                )
                self.assertEqual(parts[2][2], 1)
                shell, rim, interior = [q for _, q, *_ in parts]
                self.assertGreater(shell[:, 1].max(), rim[:, 1].max())
                self.assertAlmostEqual(rim[:, 0].mean(), x + 0.5, delta=2)
                self.assertAlmostEqual(np.ptp(rim[:, 0]), 2 * r, delta=5)
                for point in interior:
                    self.assertGreater(
                        cv.pointPolygonTest(rim.astype("f"), tuple(point), True), 0
                    )
                self.assertEqual(len(list(combined(frame))), 1)

    def test_missing_evidence(self):
        for visibility in ["none", "front", "back", "plain"]:
            with self.subTest(visibility=visibility):
                self.assertFalse(list(propose(dish(visibility=visibility))))

    def test_pair(self):
        a = dish(x=41, radius=28)
        b = dish(x=118, radius=28, seed=21)
        for frame in [np.maximum(a, b), cv.flip(np.maximum(a, b), 1)]:
            centers = sorted(parts[1][1][:, 0].mean() for _, parts in propose(frame))
            np.testing.assert_allclose(centers, [41.5, 118.5], atol=2)

    def test_concentric_lips_choose_exterior(self):
        base = dish()
        y, x = np.mgrid[:122, :160]
        d = np.hypot(x - 80, (y - 56) / 0.68)
        outer = np.where(abs(d - 54) < 2, 250, base).astype("u1")
        ((_, pieces),) = propose(outer)
        rim = pieces[1][1]
        self.assertAlmostEqual(np.ptp(rim[:, 0]), 108, delta=5)

    def test_camera_controls(self):
        base = dish()
        for frame in (
            cv.flip(base, 1),
            cv.GaussianBlur(base, (3, 3), 0.65),
            np.clip(base * 1.1, 0, 255).astype("u1"),
        ):
            ((_, pieces),) = propose(frame)
            rim = pieces[1][1]
            self.assertAlmostEqual(np.ptp(rim[:, 0]), 88, delta=5)
