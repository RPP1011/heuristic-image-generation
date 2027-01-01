"""Controls for a group of similarly lit circular domes."""

import unittest

import cv2 as cv
import numpy as np

from . import herd2_shape as hs


def scene(r=10, kind="round", n=3):
    canvas = np.full((120, 160, 3), [32, 43, 60], "f")
    y, x = np.indices(canvas.shape[:2])
    for k, (a, b) in enumerate([(-1.06, 0), (0, -1.84), (1.06, 0), (0, 1.84)][:n]):
        if kind == "spread":
            a, b = 2 * a, 2 * b
        u = (x - (80 + round(r * a))) / r
        v = (y - (60 + round(r * b))) / r
        d = u * u + v * v
        shape = d < 1
        if kind == "square":
            shape = np.maximum(abs(u), abs(v)) < 1
        lift = np.sqrt(np.maximum(1 - d, 0))
        slope = -0.55 * u - 0.68 * v
        if kind == "mismatch":
            slope = u * np.cos(2.094 * k) + v * np.sin(2.094 * k)
        level = 72 * lift + 33 * slope
        if kind == "flat":
            level *= 0
        if kind == "ramp":
            level = 38 * slope
        color = np.array([143, 74, 0]) + level[:, :, None]
        canvas[shape] = color[shape]
    return cv.GaussianBlur(canvas.clip(0, 255).astype("u1"), (3, 3), 0.7)


def detections(im):
    return hs.detect(cv.cvtColor(im, cv.COLOR_RGB2GRAY), im)


class CitrusTests(unittest.TestCase):
    def test_separate_outlines_under_scale_and_reflection(self):
        for r in (7, 10, 13, 16):
            rgb = scene(r)
            for frame in (rgb, cv.flip(rgb, 1)):
                with self.subTest(radius=r):
                    found = detections(frame)
                    self.assertEqual(len(found), 3)
                    centers = []
                    for _, parts, rule, _ in found:
                        ((name, q),) = parts
                        self.assertEqual(rule, hs.RULE)
                        self.assertEqual(name, "orange")
                        self.assertEqual(q.shape, (12, 2))
                        self.assertTrue(np.all((0 <= q) & (q <= 1)))
                        centers.append(q.mean(0) * frame.shape[1::-1])
                    self.assertGreater(np.ptp(centers, axis=0).min(), r)

    def test_same_tone_different_shape_or_light(self):
        for r in (6, 7, 9, 12, 14, 16, 18):
            for kind in ("flat", "ramp", "mismatch", "square", "spread"):
                with self.subTest(radius=r, kind=kind):
                    self.assertFalse(detections(scene(r, kind)))

    def test_requires_multiple_peaks_and_color(self):
        self.assertFalse(detections(scene(n=1)))
        self.assertFalse(detections(scene(n=2)))
        gray = cv.cvtColor(scene(), cv.COLOR_RGB2GRAY)
        self.assertFalse(hs.detect(gray))
        self.assertFalse(hs.detect(gray, cv.cvtColor(gray, cv.COLOR_GRAY2RGB)))
        self.assertFalse(hs.detect(gray[:8], scene()[:8]))

    def test_peak_order(self):
        z = hs.candidates(scene(12))
        base = hs.pack(z)
        self.assertEqual(len(base), 3)
        for seed in range(5):
            other = hs.pack(np.random.default_rng(seed).permutation(z))
            np.testing.assert_allclose(base, other)
