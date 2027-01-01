"""Vary the contour, its contents, and intervening space independently."""

import unittest

import cv2 as cv
import numpy as np

from .meal_shape import detect
from .shape_search import insert_families


def meal(x=80, radius=36, ratio=1.0, fill="mixed", seed=12):
    y, u = np.mgrid[:120, :160]
    r = np.hypot(u - x, (y - 60) / ratio) / radius
    rim = np.where(r > 1, 192, 16)
    if fill == "plain":
        texture = 138
    elif fill == "stripes":
        texture = 115 + 88 * np.sin(1.3 * u)
    elif fill == "spokes":
        texture = 130 + 50 * np.sin(12 * np.arctan2(y - 60, u - x))
    else:
        texture = cv.GaussianBlur(
            np.random.default_rng(seed).integers(52, 226, r.shape, dtype="u1"),
            (3, 3),
            0.60,
        )
    return np.where(r < 0.87, texture, rim).astype("u1")


class MealTest(unittest.TestCase):
    def test_mixed_contents_and_reversed_polarity(self):
        for x, r, k in [(45, 28, 1.0), (80, 36, 1.0), (107, 32, 0.76)]:
            image = meal(x, r, k)
            for g in [image, 255 - image]:
                with self.subTest(x=x, background=g[0, 0]):
                    ((_, parts, _, details),) = detect(g)
                    self.assertTrue(details["double_edge"])
                    self.assertEqual(
                        [n for n, q in parts], ["bowl", "bowl_rim", "bowl_interior"]
                    )
                    shell, rim, inside = [q * g.shape[::-1] for n, q in parts]
                    np.testing.assert_allclose(rim.mean(0), [x + 0.5, 60.5], atol=2)
                    self.assertLess(np.ptp(inside[:, 0]), np.ptp(rim[:, 0]))
                    self.assertGreaterEqual(shell[:, 1].max(), rim[:, 1].max())

    def test_regular_content_controls(self):
        for kind in ["plain", "stripes", "spokes"]:
            for r in [28, 36]:
                g = meal(radius=r, fill=kind)
                self.assertFalse(detect(g))
                self.assertFalse(detect(255 - g))

    def test_two_openings_have_separate_parents(self):
        image = np.where(np.arange(160) < 80, meal(40, 28), meal(120, 28, seed=21))
        fits = detect(image)
        self.assertEqual(len(fits), 2)
        rows = insert_families([], image.shape[::-1], fits)
        for j, (part, outline, _) in enumerate(rows):
            if j % 3:
                self.assertEqual(part["parent"], j - j % 3)
            else:
                self.assertNotIn("parent", part)
        only = np.where(np.arange(160) < 80, image, meal(120, 28, fill="plain"))
        ((_, left, _, _),) = detect(only)
        self.assertLess(left[0][1][:, 0].max(), 0.5)
