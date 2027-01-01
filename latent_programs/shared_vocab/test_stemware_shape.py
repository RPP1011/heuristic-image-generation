"""Structural checks on synthetic stemware at the working resolution."""

import unittest

import cv2 as cv
import numpy as np

from .stemware_shape import propose


def scene(x=80, radius=16, cup=True, support=True):
    """Draw a cup bounded by straight tapered walls and a semicircular base."""
    gray = np.full((125, 160), 65, dtype=np.uint8)
    y = 68
    r = radius
    if cup:
        top = y - round(2.6 * r)
        half = round(0.78 * r)
        walls = np.array(
            [[x - r, y - r], [x - half, top], [x + half, top], [x + r, y - r]]
        )
        cv.fillConvexPoly(gray, walls, 134)
        cv.ellipse(gray, (x, y - r), (r, r), 0, 0, 180, 22, -1)
        cv.ellipse(gray, (x, y - r), (r, r), 0, 0, 180, 211, 1, cv.LINE_AA)
        cv.polylines(gray, [walls], False, 211, 1, cv.LINE_AA)
        cv.ellipse(gray, (x, top), (half, 2), 0, 0, 360, 211, 1, cv.LINE_AA)
    if support:
        base = y + round(1.82 * r)
        cv.line(gray, (x, y), (x, base), 201, 2, cv.LINE_AA)
        cv.ellipse(
            gray,
            (x, base),
            (round(0.72 * r), round(0.2 * r)),
            0,
            0,
            360,
            201,
            1,
            cv.LINE_AA,
        )
    return cv.GaussianBlur(gray, (3, 3), 0.65)


class StemwareTest(unittest.TestCase):
    def test_parts(self):
        for x, radius in ((32, 12), (80, 16), (119, 20)):
            with self.subTest(x=x, radius=radius):
                ((score, parts),) = propose(scene(x, radius))
                self.assertGreater(score, 0)
                self.assertEqual(
                    [name for name, _ in parts],
                    [
                        "wine_glass",
                        "glass_bowl",
                        "glass_rim",
                        "glass_stem",
                        "glass_foot",
                    ],
                )
                for _, q in parts:
                    self.assertLessEqual(len(q), 12)
                    self.assertAlmostEqual(q[:, 0].mean(), x + 0.5, delta=2)
                self.assertAlmostEqual(np.ptp(parts[1][1][:, 0]), 2 * radius, delta=4)
                self.assertLess(parts[2][1][:, 1].max(), parts[3][1][:, 1].min())
                self.assertGreater(parts[4][1][:, 1].min(), parts[1][1][:, 1].max())

    def test_multiple(self):
        image = np.maximum(scene(45), scene(106, 14))
        for frame in (image, cv.flip(image, 1), 255 - image):
            detections = list(propose(frame))
            self.assertEqual(len(detections), 2)
            centers = sorted(parts[0][1][:, 0].mean() for _, parts in detections)
            self.assertGreater(centers[1] - centers[0], 55)

    def test_missing_parts(self):
        for frame in (
            scene(cup=False),
            scene(support=False),
            scene(cup=False, support=False),
            np.zeros((8, 8), "u1"),
        ):
            self.assertFalse(list(propose(frame)))
