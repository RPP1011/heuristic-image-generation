"""Pixel-only checks of shape discrimination and independent peel contours."""

import unittest

import cv2 as cv
import numpy as np

from .hands_shape import detect

_GOLD = (245, 211, 50)


def _detect(image):
    return detect(cv.cvtColor(image, cv.COLOR_RGB2GRAY), image)


class HandsTests(unittest.TestCase):
    def test_two_rotated_arcs_are_separate_editable_pieces(self):
        image = np.zeros((160, 160, 3), "u1")
        cv.ellipse(image, (80, 24), (50, 30), 0, 26, 154, _GOLD, 16)
        cv.ellipse(image, (80, 135), (50, 30), 180, 26, 154, _GOLD, 16)
        found = _detect(image)
        self.assertEqual(len(found), 2)
        centers = []
        for _, parts, _, detail in found:
            self.assertEqual(len(parts), 1)
            name, outline = parts[0]
            self.assertEqual(name, "banana")
            self.assertGreaterEqual(detail["arc_levels"], 3)
            self.assertLessEqual(len(outline), 12)
            self.assertTrue(np.all((outline > 0) & (outline < 1)))
            centers.append(outline[:, 1].mean())
        self.assertGreater(max(centers) - min(centers), 0.25)

    def test_rotation_and_color_controls(self):
        image = np.zeros((160, 160, 3), "u1")
        cv.ellipse(image, (80, 80), (50, 30), 30, 26, 154, _GOLD, 14)
        self.assertEqual(len(_detect(image)), 1)
        self.assertFalse(_detect(image[:, :, ::-1].copy()))
        self.assertFalse(detect(cv.cvtColor(image, cv.COLOR_RGB2GRAY)))

    def test_peel_colored_blobs_and_rods_are_insufficient(self):
        image = np.zeros((160, 160, 3), "u1")
        cv.line(image, (20, 26), (140, 26), _GOLD, 14)
        cv.ellipse(image, (80, 70), (50, 13), 0, 0, 360, _GOLD, -1)
        cv.circle(image, (90, 115), 25, _GOLD, -1)
        self.assertFalse(_detect(image))
