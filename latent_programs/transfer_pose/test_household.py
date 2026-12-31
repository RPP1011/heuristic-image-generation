"""Synthetic checks for off-robot camera conventions and blinded readout."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import household as h


class HouseholdTest(unittest.TestCase):
    def test_aligned_rays(self):
        rgb = np.zeros((768, 768, 3), np.uint8)
        rgb[384, 384] = [17, 35, 127]
        mapped = h.adapt(rgb)
        np.testing.assert_array_equal(mapped[95, 96], [127, 35, 17])
        self.assertEqual(mapped.shape, (192, 192, 3))

    def test_disjoint_splits(self):
        def view(x):
            p = np.eye(4)
            p[0, 3] = x
            return [((p, 1.0), "x")]

        self.assertAlmostEqual(h.check_split([view(0), view(2), view(3)]), 1.0)
        with self.assertRaises(ValueError):
            h.check_split([view(0), view(1), view(0)])

    def test_endpoint_without_depth_or_alpha(self):
        model = {
            "points": np.array([[0.0, 0.0, -1.0]]),
            "masks": np.ones((1, 1), bool),
            "parent": np.array([-1]),
            "codes": np.array([[0, 0, 0, 200, 0, 0]]),
        }
        rgb = np.full((192, 192, 3), 210, np.uint8)
        rgb[96, 116] = 0
        with patch.object(cv2, "imread", return_value=rgb) as reader:
            result = h.infer(model, [((np.eye(4), 100 / 192), "test")] * 6)
            self.assertEqual(reader.call_count, 6)
            reader.assert_called_with("test", cv2.IMREAD_COLOR)
        self.assertEqual(result["codes"]["binary"], 255)
        self.assertEqual(result["codes"]["color"], 255)
