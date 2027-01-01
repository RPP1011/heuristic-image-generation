"""Interventions on partial dish outlines."""

import unittest

import cv2 as cv
import numpy as np

from . import place_setting_shape as dishes


def setting(x=80, y=62):
    rgb = np.full((120, 160, 3), (40, 43, 41), "u1")
    cv.ellipse(rgb, (x, y), (45, 35), 0, 0, 360, (222, 221, 214), -1)
    mask = np.zeros((120, 160), "u1")
    cv.ellipse(mask, (x, y), (36, 27), 0, 0, 360, 1, -1)
    rgb[mask > 0] = np.random.default_rng(1).integers(
        [90, 35, 7], [220, 170, 73], (int(mask.sum()), 3)
    )
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), rgb


class PlaceSettingTest(unittest.TestCase):
    def test_clip_and_support(self):
        for center in [(80, 62), (100, 110), (138, 11)]:
            with self.subTest(center=center):
                offers = dishes.detect(*setting(*center))
                self.assertEqual(len(offers), 1)
                _, parts, _, evidence = offers[0]
                self.assertEqual([role for role, q in parts], ["dish", "dish_rim"])
                for _, q in parts:
                    self.assertLessEqual(len(q), 12)
                    self.assertTrue(((q >= 0) & (q <= 1)).all())
                    self.assertGreater(cv.contourArea(q.astype("f")), 0.001)
                self.assertGreater(evidence["dual_edge_fraction"], 0.78)
                self.assertAlmostEqual(evidence["rim_fraction"], 0.2, delta=0.06)
                if center[1] > 100 or center[0] > 120:
                    self.assertLess(evidence["visible_fraction"], 0.7)

    def test_break_independent_grayscale_check(self):
        gray, rgb = setting()
        self.assertFalse(dishes.detect(gray))
        self.assertFalse(dishes.detect(np.full_like(gray, 128), rgb))
        self.assertFalse(dishes.detect(255 - gray, rgb))

    def test_unconnected_spokes_do_not_form_rim(self):
        angles = np.arange(48) % 3 != 0
        result = dishes._parts([80, 62, 45, 35, 0], angles, 0.2, (160, 120))
        self.assertIsNone(result)
