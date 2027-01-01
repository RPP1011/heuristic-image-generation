"""Shape controls for isolated curved fruit and repeated lobes."""

import math
import unittest

import cv2 as cv
import numpy as np

from .fruit_shape import propose


def _arc(rise=13):
    gray = np.full((120, 160), 40, np.uint8)
    x = np.arange(40, 121)
    y = 58 + rise * (1 - ((x - 80) / 40) ** 2)
    points = np.column_stack([x, y]).round().astype("i4")
    cv.polylines(gray, [points], False, 200, 14, cv.LINE_AA)
    return cv.GaussianBlur(gray, (5, 5), 1)


def _fan(angles=(-26, 0, 26), parallel=False):
    gray = np.full((120, 160), 40, np.uint8)
    for angle in angles:
        t = math.radians(angle)
        site = (80 + 26 * math.cos(t), 60 + 26 * math.sin(t))
        ellipse = (site, (26.0, 6.0), 0 if parallel else angle)
        cv.ellipse(gray, ellipse, 175, -1, cv.LINE_AA)
    return cv.GaussianBlur(gray, (3, 3), 0.7)


class FruitShapeTest(unittest.TestCase):
    def check_parts(self, image, count):
        proposals = list(propose(image))
        self.assertEqual(len(proposals), count)
        regions = []
        for score, parts in proposals:
            self.assertTrue(0 < score <= 1)
            self.assertEqual(len(parts), 1)
            role, q = parts[0]
            self.assertEqual(role, "banana")
            self.assertTrue(3 <= len(q) <= 12)
            self.assertTrue(np.all((q >= 0) & (q <= image.shape[::-1])))
            self.assertGreater(cv.contourArea(q.astype("f")), 40)
            regions.append(q)
        return regions

    def test_curvature_and_orientation(self):
        arc = _arc()
        for image in [arc, cv.flip(arc, 0), cv.rotate(arc, cv.ROTATE_90_CLOCKWISE)]:
            (q,) = self.check_parts(image, 1)
            self.assertGreater(np.ptp(q, axis=0).max(), 78)
        self.check_parts(_arc(rise=0), 0)
        self.check_parts(_arc(rise=4), 0)

    def test_requires_divergence_and_repetition(self):
        for image in [_fan(), cv.flip(_fan(), 1)]:
            lobes = self.check_parts(image, 3)
            centers = sorted(q[:, 1].mean() for q in lobes)
            self.assertGreater(min(np.diff(centers)), 8)
        self.check_parts(_fan(parallel=True), 0)
        self.check_parts(_fan(angles=(-26, 0)), 0)

    def test_reject_rectangles_and_unbroken_disks(self):
        gray = np.full((120, 160), 40, np.uint8)
        cv.rectangle(gray, (18, 10), (138, 25), 210, -1)
        cv.circle(gray, (82, 70), 30, 180, -1)
        self.check_parts(gray, 0)
