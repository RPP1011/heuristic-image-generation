"""Controls for partial-arc and repeated opening detection."""

import unittest

import cv2 as cv
import numpy as np

from . import serving_shape as s0


def scene(radius=22, k=0.72, count=1, pattern=True, ring=True, tilt=0.0):
    y, x = np.indices((120, 160))
    rgb = np.zeros((120, 160, 3), "f") + [62, 49, 51]
    rng = np.random.default_rng(812)
    for j in range(count):
        dx = (x - 77) / radius + (count - 1 - 2 * j) * 1.15
        dy = (y - 56) / radius
        dist = np.hypot(dx, (dy - dx * tilt) / k)
        if ring:
            rgb[dist < 1.04] = [247, 240, 233]
        vals = np.full_like(dx, 0.0)
        if pattern:
            vals = rng.normal(0, 1, size=vals.shape)
            vals = cv.GaussianBlur(vals, (3, 3), 0.65)
        food = np.array([144, 92, 34]) + vals[:, :, None] * 100
        rgb[dist < 0.89] = food[dist < 0.89]
    return rgb.clip(0, 255).astype("u1")


def detect(im):
    return s0.detect(cv.cvtColor(im, cv.COLOR_RGB2GRAY), im)


class ServingTests(unittest.TestCase):
    def test_filling_and_lip_required(self):
        for r, k in [(18, 0.5), (22, 0.72), (33, 0.85), (42, 0.95)]:
            with self.subTest(radius=r, ratio=k):
                ((_, parts, rule, _),) = detect(scene(r, k))
                self.assertEqual(rule, s0.RULE)
                self.assertEqual(
                    [name for name, q in parts], ["bowl", "bowl_rim", "bowl_interior"]
                )
                for _, q in parts:
                    self.assertEqual((12, 2), q.shape)
                    self.assertTrue(((q >= 0) & (q <= 1)).all())
        self.assertFalse(detect(scene(pattern=False)))
        self.assertFalse(detect(scene(ring=False)))

    def test_low_uniform_centers_require_independent_neighbors(self):
        for r, k in [(18, 0.4), (21, 0.5)]:
            with self.subTest(radius=r, ratio=k):
                self.assertFalse(detect(scene(r, k, 1, pattern=False)))
                pair = detect(scene(r, k, 2, pattern=False))
                self.assertEqual(len(pair), 2)
                self.assertTrue(all(rule == s0.ROW for _, _, rule, _ in pair))
                midpoints = [parts[0][1][:, 0].mean() for _, parts, _, _ in pair]
                self.assertGreater(abs(midpoints[0] - midpoints[1]), 0.20)

    def test_unsuitable_inputs(self):
        for shape in ((18, 60), (90, 70)):
            g = np.zeros(shape, "u1")
            self.assertEqual(s0.detect(g), [])
            self.assertEqual(s0.detect(g, np.repeat(g[:, :, None], 3, axis=2)), [])
