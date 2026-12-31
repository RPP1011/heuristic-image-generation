"""Synthetic tests for independent soft foreground proposals."""

import json
import unittest

import numpy as np

from photoedit.saliency import locate


class SaliencyTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((75, 111, 3), 148, np.uint8)

    def test_hues_preserve_neutral_holes_and_surround(self):
        for name, color in {
            "red": (220, 30, 16),
            "orange": (255, 132, 8),
            "yellow": (246, 226, 20),
            "green": (32, 170, 40),
            "blue": (20, 80, 220),
            "purple": (154, 39, 203),
            "pink": (248, 88, 153),
        }.items():
            with self.subTest(color=name):
                a = self.rgb.copy()
                a[12:51, 36:76] = color
                a[24:32, 49:61] = 255
                a[37:48, 42:51] = 4
                original = a.copy()
                expected = np.ptp(a, axis=2) > 0
                strengths, trace = locate(a, name, "subject", None)
                self.assertEqual(strengths.dtype, np.float32)
                self.assertEqual(trace["pixels"], int(expected.sum()))
                self.assertTrue((strengths[expected] > 0.95).all())
                self.assertTrue((strengths <= 1).all())
                np.testing.assert_array_equal(strengths[~expected], 0)
                np.testing.assert_array_equal(original, a)
                self.assertEqual(
                    json.loads(json.dumps(trace, allow_nan=False))["box_xyxy"],
                    [36, 12, 76, 51],
                )

    def test_same_hue_foreground_contrast(self):
        a = self.rgb
        a[:] = (112, 172, 231)
        a[19:61, 31:66] = (14, 50, 150)
        expected = np.zeros(a.shape[:2], bool)
        expected[19:61, 31:66] = True
        weights, _ = locate(a, "blue", "object", None)
        np.testing.assert_array_equal(weights > 0, expected)

    def test_isolated_speck_and_satellite(self):
        a = self.rgb
        a[3:10, 9:16] = (238, 11, 6)
        a[19:60, 37:69] = (236, 21, 28)
        a[37, 37:69] = 0
        a[5, 82] = (225, 0, 0)
        weights, trace = locate(a, "red", "left", None)
        self.assertEqual(trace["candidates"], 2)
        self.assertEqual(trace["pixels"], 40 * 32)
        self.assertFalse(weights[:19].any())
        self.assertFalse(weights[37].any())
        np.testing.assert_array_equal(weights, locate(a, "red", "right", object())[0])

    def test_weak_edge_is_soft(self):
        a = self.rgb
        a[18:59, 39:60] = [240, 22, 30]
        a[18:59, 60] = [177, 143, 143]
        weights, _ = locate(a, "red", "object", None)
        self.assertTrue(0 < weights[30, 60] < weights[30, 59])
        self.assertFalse(weights[:, 61:].any())

    def test_abstain(self):
        for bg in [(122, 124, 122), (25, 18, 18), (225, 5, 7), (50, 50, 255)]:
            self.rgb[:] = bg
            weights, trace = locate(self.rgb, "red", "object", None)
            self.assertFalse(weights.any())
            self.assertIn("reason", trace)
        with self.assertRaises(ValueError):
            locate(self.rgb, "unknown", "object", None)
        with self.assertRaises(ValueError):
            locate(self.rgb[:, :, 0], "red", "object", None)
