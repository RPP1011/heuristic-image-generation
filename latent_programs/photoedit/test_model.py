import json
import unittest

import numpy as np
from PIL import Image

from photoedit.evaluate import measure
from photoedit.model import MODES, PhotoEditor, apply, prepare
from photoedit.test_shape import _fake_model


class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((71, 97, 3), 143, np.uint8)
        self.rgb[10:42, 10:22] = [245, 0, 0]
        self.rgb[20:32, 51:83] = [245, 0, 0]
        self.m = PhotoEditor.__new__(PhotoEditor)
        fixture = _fake_model()
        self.m.classes = fixture.classes
        self.m.bank = fixture.bank
        self.m.book = np.zeros((256, 16), np.float32)
        self.src = prepare(Image.fromarray(self.rgb), self.m.book)

    def test_odd_crop_and_unchanged_residual(self):
        strength = np.zeros((71, 97), np.float32)
        strength[13:25, 16:19] = 1
        out, grid = apply(self.src, strength, "blue")
        np.testing.assert_array_equal(out[strength == 0], self.rgb[strength == 0])
        np.testing.assert_array_equal(self.src.grid[..., 3:], grid[..., 3:])
        self.assertTrue((out[strength > 0, 2] > 100).all())
        self.assertEqual(self.src.grid.shape, (18, 25, 5))

    def test_abstention(self):
        im, trace = self.m.edit(self.src, "Remove the bench.")
        self.assertEqual(trace["status"], "unsupported")
        np.testing.assert_array_equal(im, self.rgb)
        im, trace = self.m.edit(self.src, "Turn the green bench red.")
        self.assertEqual(trace["status"], "unchanged")
        np.testing.assert_array_equal(im, self.rgb)
        with self.assertRaises(ValueError):
            apply(self.src, np.full((71, 97), np.nan), "blue")

    def test_noun_counterfactual(self):
        for method in MODES:
            a, ta = self.m.edit(self.src, "Turn the red tower blue.", method)
            b, tb = self.m.edit(self.rgb, "Turn the red bench blue.", method)
            json.dumps([ta, tb], allow_nan=False)
            if method in ("silhouette", "relative"):
                self.assertFalse(np.array_equal(a, b))
                np.testing.assert_array_equal(a[:, 50:], self.rgb[:, 50:])
                np.testing.assert_array_equal(b[:, :50], self.rgb[:, :50])
            else:
                np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(self.src.rgb, self.rgb)

    def test_background_accounting(self):
        truth = np.zeros(self.rgb.shape[:2], bool)
        truth[10:42, 10:22] = True
        actual, _ = self.m.edit(self.src, "Turn the red tower blue.", "global")
        score = measure(self.rgb, actual, truth, "blue")
        self.assertEqual(score["inside"], 384)
        self.assertEqual(score["outside"], 384)
        self.assertEqual(score["iou"], 0.5)
