"""Synthetic checks of the calibrated RGB-only route."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import photo


class PhotoTest(unittest.TestCase):
    def setUp(self):
        self.camera = (np.eye(4), 0.5)
        self.rgb = np.full((256, 256, 3), 200, np.uint8)
        self.rgb[90:160, 90:160] = [10, 50, 70]

    def test_inputs(self):
        for state in ("start", "end"):
            self.assertTrue(photo.selected(f"{state}/train/rgba/0011.png", False))
            self.assertFalse(photo.selected(f"{state}/train/rgba/0012.png", False))
            self.assertFalse(photo.selected(f"{state}/train/depth/0000.png", True))
        self.assertFalse(photo.selected("end/test/rgba/0000.png", False))
        self.assertFalse(photo.selected("gt/end/end_dynamic_rotate.ply", False))
        self.assertTrue(photo.selected("gt/end/end_dynamic_rotate.ply", True))
        with (
            patch.object(photo, "cameras", return_value=[(self.camera, "train.png")]),
            patch.object(cv2, "imread", return_value=self.rgb) as reader,
        ):
            photo.read("object", "end")
            reader.assert_called_once_with("train.png", cv2.IMREAD_COLOR)

    def test_projection(self):
        points = np.array([[0.5, 0.5, -2], [0, 0, 1], [4, 0, -2]])
        x, y, z, valid = photo.project(points, self.camera, 128)
        self.assertEqual((x[0], y[0], z[0]), (80, 48, 2))
        np.testing.assert_array_equal(valid, [True, False, False])

    def test_occlusion(self):
        points = np.array([[0, 0, -1], [0, 0, -2]])
        support, masks = photo.render(
            points, self.camera, {"moving": np.array([False, True])}
        )
        self.assertEqual(support.sum(), 1)
        self.assertFalse(masks["moving"].any())

    def test_color_and_free_space(self):
        img, outside = photo.extract(self.rgb)
        # A visible center, an occluded point, a contradiction and an offscreen point.
        points = np.array([[0, 0, -1], [0, 0, -2], [0.7, 0, -1], [3, 0, -1]])
        votes, color, count = photo.evidence(
            points, points, [(self.camera, img, outside)]
        )
        np.testing.assert_array_equal(votes, [0, 0, 1, 0])
        np.testing.assert_array_equal(count, [1, 0, 0, 0])
        np.testing.assert_array_equal(color[0], self.rgb[128, 128])

    def test_identical_states(self):
        view = (self.camera, *photo.extract(self.rgb))
        shell = np.array([[0, 0, -1], [0.1, 0, -1]])
        with patch.object(photo, "hull", return_value=shell):
            results, _ = photo.infer([view] * 2, [view] * 2, [self.camera])
        silhouettes, masks = results[0]
        np.testing.assert_array_equal(silhouettes["start"], silhouettes["end"])
        for key, mask in masks.items():
            if key != "all_object":
                self.assertFalse(mask.any(), key)
