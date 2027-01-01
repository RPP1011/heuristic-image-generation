"""Geometric controls for the side-on parasol group detector."""

import unittest

import cv2 as cv
import numpy as np

from .umbrella_shape import propose


def pair(width=39, depth=0.24, stem=True):
    gray = np.full((100, 160), 100, np.uint8)
    for x in (42, 112):
        t = np.linspace(-0.5, 0.5, 11)
        q = np.stack(
            [x + t * width, 40 - depth * width * (1 - 3 * t * t - 0.5 * abs(t))], axis=1
        )
        cv.fillConvexPoly(gray, np.rint(q).astype("i4"), 216, lineType=cv.LINE_AA)
        if stem:
            cv.line(gray, (x, 41), (x, 80), 20, 1, cv.LINE_AA)
    return gray


class UmbrellaShapeTest(unittest.TestCase):
    def test_scale_polarity_and_separate_fabric(self):
        for width, depth in ((27, 0.19), (39, 0.24), (56, 0.30)):
            gray = pair(width, depth)
            for scene in (gray, 255 - gray):
                items = list(propose(scene))
                self.assertEqual(len(items), 2)
                centers = []
                for score, parts in items:
                    self.assertEqual(len(parts), 1)
                    role, q = parts[0]
                    self.assertEqual(role, "umbrella")
                    self.assertLess(np.max(q[:, 1]), 44)
                    self.assertTrue(0 < score <= 1)
                    centers.append(q[:, 0].mean())
                np.testing.assert_allclose(sorted(centers), [42, 112], atol=4)

    def test_requires_support_on_both(self):
        self.assertEqual(list(propose(pair(stem=False))), [])
        gray = pair()
        gray[41:, 70:] = 100
        self.assertEqual(list(propose(gray)), [])

    def test_does_not_double_count_a_single_arc(self):
        gray = pair()
        gray[:, 70:] = 100
        self.assertEqual(list(propose(gray)), [])
