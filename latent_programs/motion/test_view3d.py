"""Synthetic calibration and photometric checks. No preview frames required."""

import unittest

import numpy as np

from motion.view3d import PIXELS, Camera, _pack, frame, metrics, render, sweep


def camera(x=0.0):
    return Camera(
        np.eye(3, dtype="f"),
        np.array([x, 0, 0], "f"),
        np.array([80, 80], "f"),
        np.array([63.5, 63.5], "f"),
        0.0,
    )


class ViewTests(unittest.TestCase):
    def test_camera_roundtrip(self):
        cam = camera(0.41)
        cam.k1 = 0.06
        cam.focal[0] = 152
        cam.rotation = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], "f")
        uv = np.array([[19.0, 17.0], [47.0, 109.0], [67.0, 10.0]], "f")
        rays = cam.rays(uv)
        projected, depth = cam.project(cam.center + rays * 1.23)
        np.testing.assert_allclose(uv, projected, atol=1e-4)
        np.testing.assert_allclose(depth, 1.23)

    def test_reference_frame(self):
        cams = []
        for theta in np.arange(0, 2 * np.pi, np.pi / 4):
            c, s = np.cos(theta), np.sin(theta)
            cam = camera()
            cam.rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], "f")
            cam.center = np.array([1, 2, 3], "f") - 2 * cam.rotation[:, 2]
            cams.append(cam)
        origin, radius = frame(cams)
        np.testing.assert_allclose(origin, [1, 2, 3], atol=1e-6)
        self.assertAlmostEqual(radius, 2, places=6)

    def test_known_plane(self):
        # Each view shifts by f*x/z pixels. The fronto-parallel plane at z=2
        # is deliberately separate from the prior at z=2.15.
        image = np.random.default_rng(7).uniform(0, 255, (128, 128, 3)).astype("f")
        offsets = [0, 8, -8, 16, -16]
        images = np.stack([np.roll(image, k, axis=1) for k in offsets])
        cams = [camera(k / 40) for k in offsets]
        depths, cost = sweep(images, cams, 0, np.array([0, 0, 2.15], "f"), 2.0)
        np.testing.assert_allclose(depths[10:-10, 10:-10], 2, atol=0.01)
        self.assertLess(float(cost[10:-10, 10:-10].mean()), 1)

    def test_one_point_per_voxel_and_bounded_range(self):
        cloud = _pack(
            np.array([[0, 0, 0], [0, 0, 0], [5, 0, 0]], "f"),
            np.full((3, 3), 255, "f"),
            np.full(3, 7),
            np.ones(3),
            np.zeros(3),
            1,
        )
        self.assertEqual(cloud.shape, (1, 6))
        self.assertEqual(int(cloud[0, 5]), 255)
        self.assertEqual((int(cloud[0, 3]) << 8) + int(cloud[0, 4]), 32767)

    def test_quantization_and_render_without_source_images(self):
        cam = camera()
        origin = np.array([0, 0, 2], "f")
        pts = (cam.rays(PIXELS[1::2, 1::2]) * 2).reshape(-1, 3)
        size = len(pts)
        cloud = _pack(
            pts,
            np.tile([255.0, 0.0, 0.0], (size, 1)),
            np.zeros(size),
            np.ones(size),
            origin,
            2,
        )
        self.assertEqual(cloud.dtype, np.uint8)
        self.assertEqual(cloud.shape[1], 6)
        out, coverage = render(cloud, origin, 2, [cam], cam)
        self.assertGreater(coverage, 0.95)
        np.testing.assert_array_equal(out[:, :, 0], 255)
        np.testing.assert_array_equal(out[:, :, 1:], 0)
        self.assertEqual(metrics(out, out)["mae"], 0)
