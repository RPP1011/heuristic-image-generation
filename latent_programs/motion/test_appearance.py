"""Test quantized appearance evidence on known views and timeline gaps."""

import unittest

import numpy as np

from . import appearance
from .test_locked import camera


class AppearanceTest(unittest.TestCase):
    def test_identical_cameras(self):
        images = np.zeros((8, 128, 128, 3), np.uint8)
        images[1:3] = 60
        cams = [camera()] * 8
        code = appearance.observe(
            images, cams, np.array([0, 0, 2]), 2.0, "!808080/64", [64, 64]
        )
        self.assertEqual(code["search"], "003c3c0000000000")
        self.assertFalse(appearance.visible(code["search"], np.arange(8), 1.5)[0])
        self.assertTrue(appearance.visible(code["search"], np.arange(8), 2.5)[0])

    def test_reacquire_texture(self):
        rng = np.random.default_rng(739)
        texture = rng.integers(0, 256, (128, 128, 3), np.uint8)
        imgs = np.stack([texture] + [np.roll(texture, 2, axis=1)] * 7)
        code = appearance.observe(
            imgs, [camera()] * 8, np.array([0, 0, 2]), 2.0, "!808080/64", [64, 64]
        )
        self.assertEqual(bytes.fromhex(code["search"])[1], 12)
        self.assertGreater(bytes.fromhex(code["fixed"])[1], 35)

    def test_timeline(self):
        code = "0014281e00000416"
        times = np.array([0, 3, 7, 9, 13, 15, 19, 21])
        self.assertEqual(appearance.errors(code, times, 5)["linear"], 30)
        self.assertEqual(appearance.errors(code, times, 23)["linear"], 22)
        with self.assertRaises(ValueError):
            appearance.errors(code, np.zeros(8), 5)
        with self.assertRaises(ValueError):
            appearance.errors("00", times, 5)
