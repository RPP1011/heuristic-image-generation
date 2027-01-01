"""Control the string bed, fork and handle independently."""

import unittest

import cv2 as cv
import numpy as np

from .racket_shape import finer, propose, supplement
from .room_rules import Pieces


def example(width=40, height=29, n=18, strings=True, handle=True, fork=True):
    y, x = np.mgrid[:160, :216]
    x = (x - 76) / width
    y = (y - 83) / height
    radial = np.hypot(x, y)
    grid = np.cos(x * np.pi * n) + np.cos(y * np.pi * n)
    gray = np.full(x.shape, 38.0)
    if strings:
        gray = np.where(radial < 0.92, 96 + grid * 28, gray)
    gray = np.where(abs(radial - 1) < 0.033, 221, gray)
    if handle:
        gray[(x >= 1.56) & (x <= 2.54) & (abs(y) < 0.14)] = 220
    if fork:
        gray[
            (x >= 0.75) & (x < 1.65) & (abs(abs(y) - (0.60 - (x - 0.8) * 0.63)) < 0.05)
        ] = 212
    return gray.astype("u1")


class RacketTest(unittest.TestCase):
    def test_supported_oval(self):
        for a, b in [(40, 29), (30, 22), (38, 24)]:
            with self.subTest(axes=(a, b)):
                ((score, parts),) = propose(example(a, b))
                self.assertGreater(score, 0)
                self.assertEqual(
                    [name for name, _ in parts],
                    [
                        "tennis_racket",
                        "racket_strings",
                        "racket_throat",
                        "racket_throat",
                        "racket_handle",
                    ],
                )
                self.assertTrue(all(3 <= len(q) <= 12 for _, q in parts))
                hoop, strings, top, bottom, handle = [q for _, q in parts]
                np.testing.assert_allclose(hoop.mean(0), [76.5, 83.5], atol=3)
                self.assertLess(np.ptp(strings[:, 0]), np.ptp(hoop[:, 0]))
                self.assertGreater(handle[:, 0].min(), hoop[:, 0].max())
                self.assertTrue(top[:, 1].max() < bottom[:, 1].min())
                self.assertLess(
                    abs(top[-1, 1] - bottom[-1, 1]), abs(top[0, 1] - bottom[0, 1])
                )

    def test_missing_parts(self):
        for controls in [
            {"handle": False},
            {"fork": False},
            {"strings": False},
            {"n": 6},
        ]:
            with self.subTest(controls=controls):
                self.assertFalse(list(propose(example(**controls))))

    def test_contrast_and_orientation(self):
        g = example()
        for image, axis, sign in [
            (g, 0, 1),
            (255 - g, 0, 1),
            (cv.flip(g, 1), 0, -1),
            (np.rot90(g), 1, -1),
        ]:
            ((_, parts),) = propose(image)
            vector = parts[-1][1].mean(0) - parts[0][1].mean(0)
            self.assertGreater(sign * vector[axis], 75)
            self.assertAlmostEqual(vector[1 - axis], 0, delta=1)

    def test_fine_search_duplicate_and_sibling(self):
        gray = example()
        self.assertFalse(list(finer(cv.cvtColor(gray, cv.COLOR_GRAY2RGB))))
        large = np.pad(gray, ((40, 40), (52, 52)), constant_values=38)
        ((score, parts),) = finer(cv.cvtColor(large, cv.COLOR_GRAY2RGB))
        for _, q in parts:
            self.assertTrue(np.all((0 <= q) & (q <= 1)))
        items = Pieces(np.array([640, 480]))
        self.assertEqual(supplement(items, [(score, parts)]), 1)
        self.assertEqual(supplement(items, [(score, parts)]), 0)
        second = [(name, q + [0, 0.28]) for name, q in parts]
        self.assertEqual(supplement(items, [(score, second)]), 1)
        self.assertEqual(
            [p.get("parent") for p, _, _ in items.rows],
            [None, 0, 0, 0, 0, None, 5, 5, 5, 5],
        )
        items.rows = [({}, None, {})] * 92
        self.assertEqual(supplement(items, [(score, parts)]), 0)
