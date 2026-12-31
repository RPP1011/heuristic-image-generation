"""Synthetic reciprocal epipolar matching without probe or target data."""

import json
import unittest

import numpy as np

from . import anchor, texture_match
from .test_ray_match import rig


class TextureMatchTests(unittest.TestCase):
    def setUp(self):
        self.images, self.cams = rig()
        self.cloud = np.array([[128, 128, 128, 0, 0, 31]], np.uint8)
        self.origin = np.array([0.0, 0.0, 1.1])

    def locate(self, click=(64, 64)):
        return texture_match.locate(
            self.cloud, self.origin, 1.0, self.cams, self.images, click
        )

    def test_reciprocal_match_with_occluded_views(self):
        self.images[-2:] = 100
        path, trace = self.locate()
        c, n = anchor.unpack(path)
        self.assertEqual(n, 64)
        self.assertTrue(trace["used"])
        self.assertLess(abs(trace["depth"] - 1), 0.01)
        self.assertGreater(trace["front_depth"], 1.09)
        self.assertLess(abs(self.origin[2] + (c[2] - 127.5) / 128 - 1), 0.01)
        self.assertTrue(all(row["cycle_px"] <= 2 for row in trace["votes"]))
        self.assertEqual([v["view"] for v in trace["votes"]], [1, 2, 3, 4, 5])
        json.dumps(trace, allow_nan=False)

    def test_constant_fallback_to_original_code(self):
        self.images.fill(128)
        click = [62.5, 63.125]
        path, trace = self.locate(click)
        self.assertFalse(trace["used"])
        self.assertEqual(trace["votes"], [])
        self.assertEqual(
            path, anchor.vote(self.cloud, self.origin, 1.0, self.cams[0], click)[0]
        )

    def test_border_and_repeatability(self):
        a = self.locate((0, 127))
        b = self.locate((0, 127))
        self.assertEqual(a, b)
        json.dumps(a, allow_nan=False)

    def test_bad_inputs(self):
        for bad in ((-1, 64), (128, 2), (np.nan, 0)):
            with self.assertRaises(ValueError):
                self.locate(bad)
        self.images = self.images[:7]
        with self.assertRaises(ValueError):
            self.locate()
