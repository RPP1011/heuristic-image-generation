"""Test independence of color, boundary and readable interior evidence."""

import unittest

import cv2 as cv
import numpy as np

from .shape_search import insert_families
from .test_octagon_shape import synthetic
from .wayside_shape import detect


def panel(**opts):
    g = synthetic(**opts)
    r = g.copy()
    r[g < 116] = 165
    return np.stack([r, g, g], axis=2)


def families(image):
    gray = cv.resize(cv.cvtColor(image, cv.COLOR_RGB2GRAY), (80, 64))
    return insert_families([], np.array([80, 64]), detect(gray, image))


class SourceSigns(unittest.TestCase):
    def test_scale_and_rotation(self):
        for angle in (-15, 0, 12, 30, 45):
            for radius in (16, 25, 35, 49):
                with self.subTest(angle=angle, radius=radius):
                    ((part, outline, _),) = families(panel(angle=angle, radius=radius))
                    self.assertEqual(part["role"], "stop_sign")
                    self.assertEqual(outline.shape, (8, 2))
                    np.testing.assert_allclose(outline.mean(0), [40, 32], atol=2)

    def test_required_evidence(self):
        for text in ("", "POST", "SLOW"):
            self.assertFalse(families(panel(text=text)))
        for shape in ("circle", "square"):
            self.assertFalse(families(panel(shape=shape)))
        self.assertFalse(families(np.repeat(synthetic()[:, :, None], 3, axis=2)))
        self.assertFalse(detect(synthetic()))
        self.assertFalse(detect(synthetic(), panel()[:4, :3]))

    def test_distinct_panels(self):
        img = np.concatenate([panel(radius=30), panel(radius=26)], axis=1)
        rows = families(img)
        self.assertEqual(len(rows), 2)
        np.testing.assert_allclose(
            sorted(poly.mean(0)[0] for _, poly, _ in rows), [20, 60], atol=1
        )
