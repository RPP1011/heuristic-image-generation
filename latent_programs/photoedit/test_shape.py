"""Only synthetic silhouettes and RGB arrays."""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from photoedit.shape import locate


def _fake_model():
    tall = np.ones((32, 12), dtype=np.uint8)
    wide = np.ones((12, 32), dtype=np.uint8)
    boot = np.zeros((32, 32), dtype=np.uint8)
    boot[:, :10] = 1
    boot[-10:] = 1
    model = SimpleNamespace(classes={}, bank={})
    for i, (name, mask) in enumerate(
        zip(("tower", "bench", "boot"), (tall, wide, boot), strict=True)
    ):
        model.classes[name] = [{"annotation": i}]
        model.bank[f"m{i}"] = np.packbits(mask)
        model.bank[f"c{i}"] = mask[::4, ::4, None]
    return model


class ShapeTests(unittest.TestCase):
    def setUp(self):
        self.model = _fake_model()
        self.rgb = np.full((128, 128, 3), 180, np.uint8)

    def locate(self, noun, color="red"):
        before = self.rgb.copy()
        alpha, trace = locate(self.rgb, color, noun, self.model)
        json.dumps(trace, allow_nan=False)
        np.testing.assert_array_equal(self.rgb, before)
        self.assertEqual(alpha.dtype, np.float32)
        self.assertEqual(alpha.shape, self.rgb.shape[:2])
        self.assertTrue(((alpha >= 0) & (alpha <= 1)).all())
        return alpha, trace

    def test_noun_decides_between_identical_colors(self):
        self.rgb[48:80, 20:32] = [245, 0, 0]
        self.rgb[58:70, 86:118] = [245, 0, 0]
        for noun, box in [("tower", [20, 48, 32, 80]), ("bench", [86, 58, 118, 70])]:
            alpha, trace = self.locate(noun)
            self.assertEqual(trace["candidates"][0]["box_xyxy"], box)
            self.assertEqual(alpha.sum(), 384)

    def test_mirrored_shape(self):
        self.rgb[48:80, 36:46] = [240, 0, 0]
        self.rgb[70:80, 14:46] = [240, 0, 0]
        self.rgb[48:80, 82:114] = [240, 0, 0]
        alpha, trace = self.locate("boot")
        self.assertEqual(trace["candidates"][0]["match"], 1.0)
        self.assertFalse(alpha[:, 64:].any())

    def test_neutral_detail_and_background(self):
        self.rgb[:32] = [0, 0, 220]
        self.rgb[44:92, 50:68] = [0, 0, 220]
        self.rgb[58:60, 50:68] = [240, 240, 240]
        self.rgb[68:74, 52:56] = [240, 20, 20]
        alpha, trace = self.locate("tower", "blue")
        self.assertEqual(trace["status"], "selected")
        expected = np.zeros_like(alpha)
        expected[44:92, 50:68] = 1
        expected[58:60] = 0
        expected[68:74, 52:56] = 0
        np.testing.assert_array_equal(alpha, expected)

    def test_no_candidate(self):
        for rgb in [[155, 155, 155], [240, 0, 0], [0, 150, 0], [15, 0, 0]]:
            self.rgb[:] = rgb
            alpha, trace = self.locate("boot")
            self.assertFalse(alpha.any())
            self.assertEqual(trace["status"], "no_candidate")

    def test_other_hues(self):
        for color, rgb in [
            ("orange", [255, 127, 0]),
            ("green", [40, 210, 40]),
            ("purple", [170, 0, 255]),
            ("pink", [255, 90, 170]),
            ("yellow", [230, 230, 20]),
        ]:
            self.rgb[36:68, 60:72] = rgb
            alpha, _ = self.locate("tower", color)
            self.assertEqual(alpha.sum(), 384)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            locate(self.rgb.astype("f"), "red", "bench", self.model)
        with self.assertRaises(ValueError):
            locate(self.rgb, "red", "unknown", self.model)
