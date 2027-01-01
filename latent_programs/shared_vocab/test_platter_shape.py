"""Positive and negative controls for repeated cut-vegetable geometry."""

import unittest

import cv2 as cv
import numpy as np

from .platter_shape import detect


def sections(count=5, texture=True, shift=0):
    rng = np.random.default_rng(104)
    noise = rng.normal(0, 20 if texture else 0, (120, 160, 1))
    rgb = np.clip(np.array([187, 157, 118]) + noise, 0, 255).astype("u1")
    for x, y in [(32, 35), (56, 89), (72, 34), (98, 71), (128, 37)][:count]:
        cv.ellipse(rgb, (x + shift, y), (9, 7), 20, 0, 360, (186, 74, 8), -1)
    return rgb


class TestPlatterShape(unittest.TestCase):
    def test_repeated_sections(self):
        for shift in [0, 9]:
            image = sections(shift=shift)
            parts = detect(image[:, :, 1], image)
            self.assertEqual(len(parts), 5)
            centers = sorted(float(f[0][1][:, 0].mean() * 160) for _, f, _, _ in parts)
            np.testing.assert_allclose(
                centers, np.array([32, 56, 72, 98, 128]) + shift, atol=2
            )
            for score, family, _, _ in parts:
                self.assertGreater(score, 0)
                [(role, outline)] = family
                self.assertEqual(role, "carrot")
                self.assertTrue(3 <= len(outline) <= 12)
                self.assertTrue(np.all((outline >= 0) & (outline <= 1)))

    def test_collinear_marks(self):
        rgb = sections(0)
        for x in range(20, 150, 26):
            cv.ellipse(rgb, (x, 60), (9, 7), 20, 0, 360, (186, 74, 8), -1)
        self.assertFalse(detect(rgb[:, :, 1], rgb))

    def test_controls(self):
        for rgb in [sections(1), sections(texture=False), sections()[:, :, ::-1]]:
            self.assertFalse(detect(rgb[:, :, 1], rgb))
        self.assertFalse(detect(np.zeros((120, 160), "u1")))


if __name__ == "__main__":
    unittest.main()
