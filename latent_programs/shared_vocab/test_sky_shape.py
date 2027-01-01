"""Pressure tests for open sky without any color or location labels."""

import unittest

import cv2 as cv
import numpy as np

from .sky_shape import propose


def landscape():
    y, x = np.mgrid[:110, :160]
    horizon = 40 + x // 12
    horizon[(x > 62) & (x < 84)] = 20
    ground = np.random.default_rng(27).integers(22, 158, x.shape)
    sky = 156 + y
    return np.where(y < horizon, sky, ground).astype("u1"), y < horizon


class SkyTest(unittest.TestCase):
    def test_visible_silhouette(self):
        gray, sky = landscape()
        for image, truth in [
            (gray, sky),
            (gray[:, ::-1], sky[:, ::-1]),
            (gray - 18, sky),
        ]:
            results = list(propose(image))
            self.assertEqual(len(results), 1)
            score, parts = results[0]
            self.assertGreater(score, 0.75)
            self.assertLessEqual(score, 1)
            role, polygon = parts[0]
            self.assertEqual(role, "sky")
            self.assertLessEqual(len(polygon), 12)
            self.assertTrue(np.all((polygon >= 0) & (polygon < image.shape[1::-1])))
            mask = cv.fillPoly(np.zeros_like(gray), [polygon.astype("i4")], 1) > 0
            overlap = (mask & truth).sum() / (mask | truth).sum()
            self.assertGreater(overlap, 0.93)
            self.assertFalse(mask[32, 79])

    def test_abstain_on_untextured_planes(self):
        gray, sky = landscape()
        gray[~sky] = 80
        self.assertFalse(list(propose(gray)))
        self.assertFalse(list(propose(np.full_like(gray, 245))))

    def test_studio_and_enclosed_fields(self):
        gray, sky = landscape()
        backdrop = gray.copy()
        backdrop[sky] = 247
        self.assertFalse(list(propose(backdrop)))
        self.assertFalse(list(propose(gray[::-1])))
        framed = np.pad(gray, 7, constant_values=239)
        self.assertFalse(list(propose(cv.resize(framed, (160, 110)))))
