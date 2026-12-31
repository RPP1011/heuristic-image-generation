import json
import unittest

import numpy as np

from .support_view import choose
from .view3d import Camera


def fixture():
    images = np.full((8, 128, 128, 3), 100, np.uint8)
    cams = [
        Camera(
            np.eye(3),
            np.array([x, 0.0, 0.0]),
            np.array([80.0, 80.0]),
            np.array([64.0, 64.0]),
            0.0,
        )
        for x in (0, 0.01, 0.36, -0.36, 0.64, 0.75, 0.82, 1.2)
    ]
    cloud = np.array([[128, 128, 128, 0, 0, 31]], np.uint8)
    origin = np.array([0.0, 0.0, 1.0])
    return cloud, origin, 1.0, cams, images, [64.0, 64.0]


class SupportTest(unittest.TestCase):
    def test_avoid_small_and_extreme_baselines(self):
        args = fixture()
        j, trace = choose(*args)
        self.assertIn(j, (2, 3))
        self.assertEqual(len(trace["views"]), 7)
        self.assertFalse(trace["views"][-1]["inside"])
        self.assertLess(trace["views"][0]["sine"], 0.1)
        self.assertEqual((j, trace), choose(*args))
        json.dumps(trace, allow_nan=False)

    def test_rgb_can_break_symmetry(self):
        args = fixture()
        images = args[4]
        images[2] = 255
        self.assertEqual(choose(*args)[0], 3)
        images[2] = 100
        images[3] = 255
        self.assertEqual(choose(*args)[0], 2)

    def test_nearer_surface_in_support_cloud(self):
        args = fixture()
        # The third camera sees a surface around the projected click but
        # substantially closer than the proposed point.
        cloud = np.vstack((args[0], [139, 128, 96, 0, 0, 2 * 32 + 31])).astype(np.uint8)
        j, trace = choose(cloud, *args[1:])
        self.assertGreater(trace["views"][1]["blocked"], 0.5)
        self.assertEqual(j, 3)

    def test_invalid(self):
        cloud, origin, radius, cams, images, click = fixture()
        with self.assertRaises(ValueError):
            choose(cloud, origin, radius, cams[:7], images, click)
        with self.assertRaises(ValueError):
            choose(cloud, origin, radius, cams, images, [130, 0])
