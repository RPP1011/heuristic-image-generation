"""Paired evidence controls for a cup seen obliquely."""

import unittest

import cv2 as cv
import numpy as np

from . import cutlery_shape
from .shape_search import insert_families


def scene(radius, height, side=True, aperture=True, extra=False, angle=0):
    rgb = np.full((150, 216, 3), 142, "u1")
    x = 105
    y = 44
    r = radius
    h = int(radius * height)
    if side:
        cv.rectangle(rgb, (x - r, y), (x + r, y + 2 * r), (48, 48, 48), -1)
        cv.ellipse(rgb, (x, y + 2 * r), (r, h), 0, 0, 360, (48, 48, 48), -1)
    if aperture:
        cv.ellipse(rgb, (x, y), (r, h), 0, 0, 360, (230, 230, 230), -1)
        cv.ellipse(rgb, (x, y), (r - 2, h - 2), 0, 0, 360, (89, 89, 89), -1)
    if extra:
        cv.ellipse(rgb, (x, y + int(1.5 * r)), (r, h), 0, 0, 360, (230, 230, 230), -1)
    if angle:
        rgb = cv.warpAffine(rgb, cv.getRotationMatrix2D((x, y), angle, 1.0), (216, 150))
    g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    return cutlery_shape.detect(g, rgb)


class CupTests(unittest.TestCase):
    def test_opening_and_body_both_needed(self):
        for angle in [-10, 0, 7]:
            for radius in [17, 21, 26]:
                with self.subTest(radius=radius, angle=angle):
                    full = scene(radius, 0.47, angle=angle)
                    self.assertEqual(len(full), 1)
                    score, parts, rule, info = full[0]
                    self.assertEqual(
                        [r for r, _ in parts], ["cup", "cup_rim", "cup_opening"]
                    )
                    self.assertEqual(rule, cutlery_shape.RULE)
                    self.assertGreater(info["base_support"], 0.48)
                    self.assertGreater(score, 1.7)
                    for _, q in parts:
                        self.assertLessEqual(len(q), 12)
                        self.assertTrue(np.all((q >= 0) & (q <= 1)))
                    self.assertFalse(scene(radius, 0.47, side=False, angle=angle))
                    self.assertFalse(scene(radius, 0.47, aperture=False, angle=angle))
                    self.assertFalse(scene(radius, 0.47, extra=True, angle=angle))

    def test_independent_support_and_duplicate_filter(self):
        found = scene(21, 0.47)
        size = np.array([216, 150])
        rows = insert_families([], size, found, trace=True)
        self.assertEqual(len(rows), 3)
        self.assertEqual([v[0].get("parent") for v in rows], [None, 0, 0])
        self.assertIs(insert_families(rows, size, found), rows)
        self.assertLess(np.ptp(rows[2][1][:, 0]), np.ptp(rows[1][1][:, 0]))

    def test_blank_abstains(self):
        for shape in [(20, 14), (140, 200)]:
            self.assertFalse(cutlery_shape.detect(np.full(shape, 100, "u1")))
