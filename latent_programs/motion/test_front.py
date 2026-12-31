"""Synthetic checks for screen coverage, occlusion and localized edits."""

import unittest

import numpy as np

from motion.front import draw
from motion.view3d import Camera


class FrontTest(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(
            np.eye(3), np.zeros(3), np.full(2, 128.0), np.full(2, 64.0), 0.0
        )
        # Choose an origin that makes (0, 0, 2) exactly representable.
        self.origin = np.array([0.0, 0.0, 2.0]) + 0.5 / 128
        self.red = [124, 0, 31]
        self.green = [3, 224, 31]
        self.blue = [0, 31, 31]

    def render(self, xyz, tags):
        encoding = (
            self.origin,
            1.0,
            [self.cam],
            np.array(tags, dtype=np.uint8).reshape(-1, 3),
        )
        return draw(np.array(xyz, dtype=float).reshape(-1, 3), encoding, self.cam)

    def test_one_centered_sample_does_not_expand(self):
        rgb, mask = self.render([[0, 0, 2]], [self.green])
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(mask[64, 64])
        np.testing.assert_array_equal(rgb[64, 64], [0, 255, 0])
        self.assertTrue(np.all(rgb[~mask] == 232))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(mask.dtype, bool)

    def test_occluded_repaint_and_point_order(self):
        xyz = [[0, 0, 2], [0, 0, 2.5]]
        rgb, mask = self.render(xyz, [self.red, self.blue])
        changed, other = self.render(xyz[::-1], [self.green, self.red])
        np.testing.assert_array_equal(rgb[64, 64], [255, 0, 0])
        np.testing.assert_array_equal(changed, rgb)
        np.testing.assert_array_equal(mask, other)

    def test_adjacent_colors_and_membership(self):
        xyz = [[0, 0, 2], [-2 / 128, 0, 2]]
        rgb, mask = self.render(xyz, [self.red, self.blue])
        changed, other = self.render(xyz, [self.green, self.blue])
        np.testing.assert_array_equal(mask, other)
        np.testing.assert_array_equal(np.argwhere((changed != rgb).any(2)), [[64, 64]])
        np.testing.assert_array_equal(rgb[64, 65], [0, 0, 255])

    def test_empty_and_clipped(self):
        for xyz in [[], [[0, 0, 5]], [[0, 0, -2]]]:
            rgb, mask = self.render(xyz, [self.blue] * len(xyz))
            self.assertFalse(mask.any())
            self.assertTrue((rgb == 232).all())
        self.cam.principal[:] = [0, 127]
        rgb, mask = self.render([[0, 0, 2]], [self.blue])
        self.assertEqual(mask.sum(), 1)
        np.testing.assert_array_equal(rgb[127, 0], [0, 0, 255])

    def test_behind_camera(self):
        self.cam.rotation = np.diag([-1.0, 1.0, -1.0])
        _, mask = self.render([[0, 0, 2]], [self.green])
        self.assertFalse(mask.any())


if __name__ == "__main__":
    unittest.main()
