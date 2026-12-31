"""Synthetic tests for projection, relative visibility and paired reporting."""

import unittest

import numpy as np

from motion import resolve
from motion.view3d import Camera


def _camera():
    return Camera(
        np.eye(3, dtype="f"),
        np.zeros(3, "f"),
        np.array([90, 90], "f"),
        np.array([63.5, 63.5], "f"),
        0,
    )


def _render(points):
    cam = _camera()
    return resolve.render(
        np.array(points, np.uint8), np.array([0, 0, 2], "f"), 2.0, [cam], cam
    )


class ResolveTests(unittest.TestCase):
    def test_splat_conserves_mass_and_linear_coordinates(self):
        p = np.array([[4.25, 10.5], [16.25, 11.75]])
        w = resolve._splat(p, np.ones((2, 1)))[:, :, 0]
        y, x = np.indices(w.shape)
        self.assertAlmostEqual(w.sum(), 2)
        self.assertAlmostEqual((w * x).sum(), p[:, 0].sum())
        self.assertAlmostEqual((w * y).sum(), p[:, 1].sum())

    def test_foreground_and_confidence(self):
        # Red in front of blue on the same ray, with equal quality.
        near = [128, 128, 95, 124, 0, 31]
        far = [128, 128, 161, 0, 31, 31]
        image, _ = _render([near, far])
        self.assertGreater(int(image[64, 64, 0]), int(image[64, 64, 2]))
        # Reduce the nearer point's confidence. Evidence now favors blue.
        second, _ = _render([[*near[:-1], 0], far])
        self.assertLess(int(second[64, 64, 0]), int(image[64, 64, 0]))

    def test_order_and_determinism(self):
        points = [[128, 128, 128, 124, 0, 31], [112, 128, 128, 124, 0, 31]]
        a, _ = _render(points)
        b, _ = _render(points[::-1])
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(a.shape, (128, 128, 3))
        np.testing.assert_array_equal(a[64, 64], [255, 0, 0])

    def test_paired_interval_has_consistent_sign(self):
        row = {
            key: {"mae": 3, "center_mae": 3, "ssim": 0.5, "psnr": 14}
            for key in ("stereo", "stereo_uniform")
        }
        row["candidate"] = {"mae": 2, "center_mae": 1, "ssim": 0.75, "psnr": 16}
        result = resolve._paired([row] * 3)
        self.assertEqual(result["stereo"]["mae"]["gain"], 1)
        self.assertEqual(result["stereo_uniform"]["ssim"]["interval"], [0.25, 0.25])
