"""Counterfactual controls for a tightly packed fruit display."""

import unittest

import cv2 as cv
import numpy as np

from . import crate_shape as cs


def source(d=16, kind="domes"):
    canvas = np.full((240, 320, 3), [38, 55, 62], "f")
    y, x = np.indices((d + 1, d + 1))
    u = (x - d / 2) / (d * 0.49)
    v = (y - d / 2) / (d * 0.49)
    r = u * u + v * v
    lift = np.sqrt(np.maximum(1 - r, 0))
    mask = r < 1
    if kind == "flat":
        lift = 0 * lift + 0.6
    if kind == "square":
        mask = np.maximum(abs(u), abs(v)) < 0.91
        lift = np.sqrt(np.maximum(1 - np.maximum(u * u, v * v), 0))
    c = np.array([142, 37, 1]) + lift[:, :, None] * np.array([97, 106, 33])
    for j in range(5):
        for i in range(7):
            if kind == "few" and (j > 1 or i > 2):
                continue
            a, b = i - 3 + 0.45 * (j % 2), j - 2
            if kind == "spread":
                a *= 1.95
                b *= 1.95
            l = 160 + round(a * d) - d // 2
            t = 120 + round(b * d * 0.92) - d // 2
            canvas[t : t + d + 1, l : l + d + 1][mask] = c[mask]
    return cv.GaussianBlur(canvas.astype("u1"), (3, 3), 0.76)


def detect(im):
    return cs.detect(cv.resize(cv.cvtColor(im, cv.COLOR_RGB2GRAY), (160, 120)), im)


class CrateTests(unittest.TestCase):
    def test_multiple_scales_and_poses(self):
        for d in (10, 16, 22):
            rgb = source(d)
            for turn in range(4):
                z = detect(np.ascontiguousarray(np.rot90(rgb, turn)))
                self.assertEqual(len(z), 35)
                for _, parts, rule, _ in z:
                    ((role, poly),) = parts
                    self.assertEqual(role, "orange")
                    self.assertEqual(rule, cs.RULE)
                    self.assertEqual(poly.shape, (12, 2))
                    self.assertTrue(np.all((poly >= 0) & (poly <= 1)))

    def test_spacing_and_shape(self):
        for d in (10, 16, 22):
            for kind in ("spread", "flat", "square", "few"):
                with self.subTest(separation=d, control=kind):
                    self.assertFalse(detect(source(d, kind)))

    def test_separate_ridges_from_curved_flanks(self):
        rgb = source()
        rows = next(cs.groups(cs.scan(rgb)))
        self.assertLess(cs.edge_coherence(rgb, rows), 0.2)
        y, x = np.indices(rgb.shape[:2])
        for direction in (x, y, x + y, x - y):
            ridges = np.repeat(
                (128 + 90 * np.cos(direction * 0.5))[:, :, None], 3, axis=2
            ).astype("u1")
            self.assertGreater(cs.edge_coherence(ridges, rows), 0.8)

    def test_invariant_contacts(self):
        data = cs.scan(source())
        original = list(cs.groups(data))
        for seed in range(4):
            groups = list(cs.groups(np.random.default_rng(seed).permutation(data)))
            self.assertEqual(len(groups), len(original))
            np.testing.assert_equal(
                np.sort(groups[0], axis=0), np.sort(original[0], axis=0)
            )
