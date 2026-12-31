"""Synthetic controls for fixed-weight RGB5 edits."""

import unittest

import cv2
import numpy as np

from . import locked, resolve
from .program import Command, Scene, colors
from .view3d import Camera


def camera(x=0.0):
    return Camera(
        np.eye(3, dtype="f"),
        np.array([x, 0, 0], "f"),
        np.array([90, 90], "f"),
        np.array([63.5, 63.5], "f"),
        0,
    )


def cloud_at(x):
    # RGB5 (15,15,15) at fixed depth with maximal confidence.
    return np.array([[i, 128, 128, 61, 239, 31] for i in x], np.uint8)


class LockedTest(unittest.TestCase):
    def setUp(self):
        self.args = (np.array([0, 0, 2], "f"), 2.0, [camera()], camera())

    def test_base_matches_resolve_on_multiple_sources(self):
        rng = np.random.default_rng(938)
        cloud = rng.integers(0, 256, size=(3000, 6), dtype=np.uint8)
        cloud[:, 3] &= 127
        cloud[:, 5] &= 63
        original = cloud.copy()
        args = (np.array([0, 0, 1.9], "f"), 1.8, [camera(0.2), camera(-0.12)], camera())
        expected, _ = resolve.render(cloud, *args)
        base, edits = locked.draw(cloud, *args, [np.arange(102), [], np.array([643])])
        np.testing.assert_array_equal(base, expected)
        np.testing.assert_array_equal(edits[1], base)
        self.assertEqual(len(edits), 3)
        self.assertTrue(np.any(edits[0] != base))
        np.testing.assert_array_equal(cloud, original)

    def test_coincident_votes_remain_equal(self):
        cloud = cloud_at([128] * 4)
        base, (one, all_points) = locked.draw(cloud, *self.args, [[1], np.arange(4)])
        # Four indistinguishable points share the same ray. Tinting one should
        # retain exactly a quarter of the support, despite the new color.
        changed = Scene(cloud).execute([Command("", tint=(20, -18, 6))])
        codes = colors(changed)[0]
        np.testing.assert_array_equal(codes, [31, 0, 21])
        expected = (3 * colors(cloud)[0] + codes) * (255 / 31) / 4
        np.testing.assert_allclose(one[64, 64], expected, atol=0.51)
        np.testing.assert_allclose(all_points[64, 64], codes * (255 / 31), atol=0.51)
        delta = one.astype(float) - base
        np.testing.assert_allclose(
            delta[64, 64], (all_points.astype(float) - base)[64, 64] / 4, atol=1
        )

    def test_invisible_and_duplicate_indices(self):
        cloud = cloud_at([0, 190, 255, 66])
        base, (off, repeat, left, right) = locked.draw(
            cloud, *self.args, [[0, 2], [1, 1, 2], [1], [3]]
        )
        np.testing.assert_array_equal(off, base)
        np.testing.assert_array_equal(repeat, left)
        self.assertGreater(int(left[64, 20, 0]) - int(base[64, 20, 0]), 100)
        self.assertGreater(int(right[64, 107, 0]) - int(base[64, 107, 0]), 100)
        self.assertLess(abs(int(left[64, 107, 0]) - int(base[64, 107, 0])), 2)

    def test_empty_camera_and_invalid_indices(self):
        with self.assertRaisesRegex(ValueError, "no points project"):
            locked.draw(cloud_at([0, 255]), *self.args, [[0]])
        with self.assertRaises(ValueError):
            locked.draw(cloud_at([128]), *self.args, [[-1]])

    def test_zero_tint_and_empty_list(self):
        cloud = cloud_at([128])
        base, edits = locked.draw(cloud, *self.args, [])
        self.assertEqual(edits, [])
        _, (off,) = locked.draw(cloud, *self.args, [[0]], tint=(0, 0, 0))
        np.testing.assert_array_equal(off, base)

    def test_frozen_bilateral_matches_guide(self):
        image = np.random.default_rng(304).uniform(0, 255, (128, 128, 3)).astype("f")
        guided = locked._apply(locked._guide(image), image)
        np.testing.assert_allclose(
            guided, cv2.bilateralFilter(image, 7, 60, 2), atol=0.002
        )
