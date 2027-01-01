"""Geometric controls for closed lids and an asymmetric white muzzle."""

import unittest

import cv2 as cv
import numpy as np

from .resting_shape import propose


def tabby(stripes=True, ears=True, lids=True):
    g = np.full((130, 150), 40, "u1")
    cv.ellipse(g, (75, 66), (44, 34), 0, 0, 360, 155, -1)
    for s in (-1, 1):
        if ears:
            cv.fillConvexPoly(
                g,
                np.array([[75 + 43 * s, 15], [75 + 39 * s, 56], [75 + 6 * s, 48]]),
                180,
            )
        if lids:
            cv.line(g, (75 + 21 * s, 63), (75 + 11 * s, 67), 20, 2)
        cv.line(g, (75 + 9 * s, 71), (75 + 9 * s, 85), 50, 3)
        if stripes:
            for x in (9, 17, 25):
                cv.line(g, (75 + x * s, 44), (75 + x * s, 59), 45, 2)
    cv.ellipse(g, (75, 93), (10, 6), 0, 0, 360, 225, -1)
    return cv.GaussianBlur(g, (3, 3), 0.55)


def bicolor(blaze=True, ears=True):
    g = np.full((104, 148), 155, "u1")
    cv.ellipse(g, (78, 46), (21, 17), 0, 0, 360, 40, -1)
    for s in [-1, 1]:
        if ears:
            cv.fillConvexPoly(
                g,
                np.array([[78 + s * 20, 22], [78 + s * 19, 39], [78 + s * 6, 34]]),
                40,
            )
        cv.line(g, (78 + 14 * s, 43), (78 + 7 * s, 45), 80, 2)
    if blaze:
        cv.ellipse(g, (80, 43), (3, 10), 0, 0, 360, 230, -1)
        cv.ellipse(g, (73, 53), (10, 4), 0, 0, 360, 230, -1)
    return cv.GaussianBlur(g, (3, 3), 0.65)


class RestingShapeTest(unittest.TestCase):
    def test_closed_eyes(self):
        g = tabby()
        for frame in (
            g,
            np.fliplr(g),
            cv.GaussianBlur(g, (3, 3), 0.7),
            cv.convertScaleAbs(g, alpha=1.1),
        ):
            [(score, parts)] = propose(frame)
            self.assertGreater(score, 0)
            self.assertEqual(
                [item[0] for item in parts],
                ["cat_head", "ear", "ear", "closed_eye", "closed_eye"],
            )
            for _, q, parent in parts[1:]:
                self.assertEqual(parent, 0)
                self.assertTrue((q >= 0).all() and (q <= g.shape[::-1]).all())
            left, right = [q.mean(0) for _, q, _ in parts[-2:]]
            self.assertAlmostEqual(right[0] - left[0], 32, delta=1)
            self.assertAlmostEqual(right[1] - left[1], 0, delta=1)

    def test_one_visible_pad(self):
        g = bicolor()
        for frame in (
            g,
            np.fliplr(g),
            cv.GaussianBlur(g, (3, 3), 0.7),
            cv.convertScaleAbs(g, alpha=1.1),
        ):
            [(_, parts)] = propose(frame)
            self.assertEqual([item[0] for item in parts], ["cat_head", "ear", "ear"])
            self.assertEqual([p[2] for p in parts[1:]], [0, 0])

    def test_missing_features(self):
        for g in (
            tabby(stripes=False),
            tabby(ears=False),
            tabby(lids=False),
            bicolor(ears=False),
            bicolor(blaze=False),
            255 - tabby(),
            255 - bicolor(),
            np.zeros((100, 160), "u1"),
        ):
            self.assertFalse(list(propose(g)))
