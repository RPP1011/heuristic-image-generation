"""Known depth under calibrated horizontal parallax."""

import unittest

import numpy as np

from .refine_tracks import refine
from .test_locked import camera


class RefineTest(unittest.TestCase):
    def setUp(self):
        self.o = np.array([0, 0, 2], "f")
        self.cams = [camera(i * 3 * 1.6 / 90) for i in range(8)]
        rng = np.random.default_rng(11)
        patch = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        self.rgb = np.stack([np.roll(patch, 3 * i, axis=1) for i in range(8)])
        self.cloud = np.array([[128, 128, 128, 0, 0, 31]], np.uint8)
        r, g, b = np.rint(patch[63, 63] * (31 / 255)).astype(int)
        packed = (r << 10) + (g << 5) + b
        self.cloud[0, 3:5] = [packed >> 8, packed & 255]

    def test_shift(self):
        original = self.cloud.copy()
        fixed, shuffled, trace = refine(self.cloud, self.o, 2, self.cams, self.rgb)
        self.assertEqual(trace[0]["accepted"], 1)
        self.assertAlmostEqual(trace[0]["example"]["depth"], 0.8, delta=0.005)
        self.assertAlmostEqual(int(fixed[0, 2]), 102, delta=1)
        np.testing.assert_array_equal(original, self.cloud)
        np.testing.assert_array_equal(fixed[:, 3:], original[:, 3:])
        np.testing.assert_array_equal(fixed, shuffled)

    def test_no_evidence(self):
        for cams, images in (
            ([camera()] * 8, self.rgb),
            (self.cams, np.zeros_like(self.rgb)),
        ):
            fixed, _, trace = refine(self.cloud, self.o, 2, cams, images)
            self.assertEqual(trace[0]["accepted"], 0)
            np.testing.assert_array_equal(fixed, self.cloud)
        with self.assertRaises(ValueError):
            refine(self.cloud, self.o, 2, self.cams, self.rgb[:7])
