import json
import unittest

import numpy as np

from .ray_match import locate
from .view3d import Camera


def rig():
    """Parallel cameras facing a textured plane at z=1, shifted whole pixels."""
    rng = np.random.default_rng(812)
    texture = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    cameras, images = [], []
    for dx in (0, 9, -8, 16, -17, 25, -24, 32):
        cameras.append(
            Camera(
                np.eye(3),
                np.array([dx / 100.0, 0, 0]),
                np.array([100.0, 100.0]),
                np.array([64.0, 64.0]),
                0,
            )
        )
        images.append(np.roll(texture, dx, axis=1))
    return np.stack(images), cameras


class MatchTest(unittest.TestCase):
    def test_plane_and_occlusion(self):
        images, cameras = rig()
        origin = np.array([0.0, 0.0, 1.15])
        images[-2:] = 100
        point, trace = locate(images, cameras, origin, 1.0, [64, 64])
        np.testing.assert_allclose(point, [0, 0, 1], atol=0.013)
        self.assertEqual(len(trace["views"]), 7)
        self.assertAlmostEqual(
            sum(row["vote"] for row in trace["views"]), trace["support"], places=5
        )
        self.assertGreater(trace["margin"], 0)
        json.dumps(trace, allow_nan=False)

    def test_textureless_falls_back_to_prior(self):
        images, cameras = rig()
        images.fill(100)
        origin = np.array([0.0, 0.0, 1.1])
        click = [61.4, 70.1]
        point, trace = locate(images, cameras, origin, 1.0, click)
        uv, z = cameras[0].project(point)
        np.testing.assert_allclose(uv, click, atol=1e-5)
        self.assertAlmostEqual(float(z), 1.1, places=5)
        self.assertEqual(trace["support"], 0)

    def test_reproducible_and_on_ray_at_border(self):
        frames, cameras = rig()
        args = frames, cameras, np.array([0, 0, 1.0]), 1.0, [0, 127]
        point, trace = locate(*args)
        same, again = locate(*args)
        np.testing.assert_array_equal(point, same)
        np.testing.assert_allclose(cameras[0].project(point)[0], [0, 127], atol=1e-5)
        self.assertEqual(trace, again)
        json.dumps(trace, allow_nan=False)

    def test_invalid(self):
        frames, cameras = rig()
        for click in ([0, np.nan], [130, 1], [4]):
            with self.assertRaises(ValueError):
                locate(frames, cameras, np.ones(3), 1.0, click)
        with self.assertRaises(ValueError):
            locate(frames[:7], cameras[:7], np.ones(3), 1.0, [64, 64])
