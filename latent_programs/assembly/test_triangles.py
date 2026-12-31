"""Synthetic mesh tests for depth, coverage and edit labels."""

import unittest

import numpy as np

from .render import CAMERAS, SCALE
from .triangles import view


def world(xy, depth, j=0):
    """Construct a calibration target at given integer-aligned image positions."""
    cam = CAMERAS[j]
    return ((np.asarray(xy) - 63.5) / SCALE) @ cam.image_axes.T + (
        3 - np.asarray(depth).reshape(-1, 1)
    ) * cam.direction


def orange(rgb):
    return rgb[:, :, 0] > rgb[:, :, 2]


class TriangleTest(unittest.TestCase):
    def test_rectangle_and_diagonal(self):
        uv = [[34, 45], [84, 45], [84, 75], [34, 75]]
        faces = np.array([[0, 1, 2], [2, 3, 0]])
        expected = np.zeros((128, 128), bool)
        expected[45:76, 34:85] = True
        for j in range(3):
            vertices = world(uv, 3, j)
            image, mask = view(vertices, faces, j)
            self.assertEqual(image.dtype, np.uint8)
            self.assertEqual(mask.dtype, np.bool_)
            np.testing.assert_array_equal(mask, expected)
            self.assertTrue((image[~mask] == 232).all())
            self.assertTrue((image[mask, 2] > image[mask, 0]).all())
            flipped, other = view(vertices, faces[:, ::-1], j)
            np.testing.assert_array_equal(other, mask)
            np.testing.assert_array_equal(flipped, image)

    def test_intersecting_planes(self):
        uv = [[32, 32], [96, 32], [32, 96]]
        # Front surface changes halfway along x, inside both triangles.
        vertices = world(uv + uv, [2.5, 3.5, 2.5, 3, 3, 3])
        faces = [[0, 1, 2], [3, 4, 5]]
        old, mask = view(vertices, faces, 0)
        rgb, new_mask = view(vertices, faces, 0, [True, False])
        np.testing.assert_array_equal(new_mask, mask)
        x = np.arange(128)
        covered = mask & (x != 64)
        np.testing.assert_array_equal(orange(rgb) & covered, covered & (x < 64))
        self.assertTrue(orange(rgb)[40, 40])
        self.assertFalse(orange(rgb)[40, 80])
        np.testing.assert_array_equal(old[mask & (x > 64)], rgb[mask & (x > 64)])

    def test_occlusion_and_coplanar_ties_across_batches(self):
        uv = [[0, 0], [127, 0], [0, 127]]
        vertices = world(uv + uv, [3, 3, 3, 2.9, 2.9, 2.9])
        # More than one batch of projected bounding-box samples.
        faces = [[0, 1, 2]] * 9 + [[3, 4, 5]] * 9
        flags = np.zeros(len(faces), bool)
        flags[9] = True
        rgb, mask = view(vertices, faces, 0, flags)
        np.testing.assert_array_equal(orange(rgb), mask)
        hidden, _ = view(vertices, faces, 0, ~flags)
        self.assertFalse(orange(hidden).any())

    def test_empty_degenerate_and_clipped_faces(self):
        v = world([[-10, 40], [40, 40], [-10, 90]], 3)
        _, mask = view(v, [[0, 1, 2]], 0)
        self.assertTrue(mask[41, 0])
        self.assertFalse(mask[:, 127].any())
        for vertices, faces in (
            (v, [[0, 1, 0]]),
            (v, np.empty((0, 3), int)),
            (v + 4 * CAMERAS[0].direction, [[0, 1, 2]]),
        ):
            image, mask = view(vertices, faces, 0)
            self.assertFalse(mask.any())
            self.assertTrue((image == 232).all())

    def test_invalid_arguments(self):
        v = np.eye(3)
        with self.assertRaises(ValueError):
            view(v, [[0, -1, 2]], 0)
        with self.assertRaises(ValueError):
            view(v, [[0, 1, 3]], 0)
        with self.assertRaises(ValueError):
            view(v, [[0, 1, 2]], 0, [True, False, True])
        with self.assertRaises(ValueError):
            view(v, [[0, 1, 2]], -1)
