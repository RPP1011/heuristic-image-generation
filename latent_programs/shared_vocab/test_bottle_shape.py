"""Structural checks on synthetic silhouettes with independent part removal."""

import unittest

import cv2 as cv
import numpy as np

from shared_vocab.bottle_shape import propose


def _scene(x=64, scale=8, label=True, cap=True):
    gray = np.full((134, 160), 184, np.uint8)
    width = 2.45 * scale
    top = 16
    neck = top + scale * 1.65
    shoulder = neck + scale
    foot = shoulder + 2.3 * width

    def fill(y, r, value):
        left = np.column_stack([x - r, y])
        right = np.column_stack([x + r, y])
        points = np.rint(np.vstack([left, right[::-1]])).astype(np.int32)
        cv.fillPoly(gray, [points], value)

    fill([top, neck, shoulder, foot - 0.08 * width, foot],
         np.array([scale / 2, scale / 2, width / 2, width / 2, 0.4 * width]), 23)
    if label:
        fill([shoulder + 0.54 * width, shoulder + 1.65 * width],
             np.full(2, 0.4 * width), 151)
    if cap:
        fill([top, top + 0.8 * scale], np.full(2, scale / 2), 72)
    return gray


class BottleShapeTest(unittest.TestCase):
    def test_parts_at_several_scales(self):
        for size in (4, 6, 8, 11):
            with self.subTest(size=size):
                gray = _scene(scale=size)
                ((score, parts),) = propose(gray)
                self.assertGreater(score, 0)
                self.assertEqual([p[0] for p in parts], [
                    "bottle", "bottle_neck", "bottle_label", "bottle_cap"])
                self.assertEqual(parts[-1][2], 1)
                for _, poly, *_ in parts:
                    self.assertTrue(np.isfinite(poly).all())
                    self.assertTrue(((poly >= 0) & (poly <= gray.shape[::-1])).all())
                    self.assertGreater(cv.contourArea(poly.astype("f")), 0)

    def test_cap_requires_a_seam(self):
        ((_, parts),) = propose(_scene(cap=False))
        self.assertEqual([p[0] for p in parts], [
            "bottle", "bottle_neck", "bottle_label"])

    def test_separate_instances_and_reflection(self):
        pair = np.minimum(_scene(x=40), _scene(x=112))
        for gray, expected in [(pair, [40.5, 112.5]), (pair[:, ::-1], [47.5, 119.5])]:
            xs = sorted(parts[0][1][:, 0].mean() for _, parts in propose(gray))
            np.testing.assert_allclose(xs, expected, atol=1)

    def test_required_structure(self):
        bar = _scene()
        bar[16:38, 54:75] = 23
        for gray in (bar, _scene(label=False), np.zeros_like(bar), _scene().T):
            self.assertFalse(list(propose(gray)))


if __name__ == "__main__":
    unittest.main()
