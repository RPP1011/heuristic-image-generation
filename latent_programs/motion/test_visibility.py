"""Construct depth-ordered crossings without loading any video."""

import unittest

import numpy as np

from .cohesion import POINTS
from .visibility import _labels, _range, detect, forecast, ordered, overlap


def still():
    return {
        "seg": np.ones((2, 128, 128), np.uint8),
        "depth": np.full((2, 128, 128), 10.0),
        "dynamic": np.array([False, True, False]),
        "focal": 80.0,
        "pose": np.zeros((2, 3)),
        "quat": np.tile([1.0, 0, 0, 0], (2, 1)),
        "attitudes": np.tile([1.0, 0, 0, 0], (2, 2, 1)),
        "centers": np.zeros((2, 2, 3)),
        "flow": np.zeros((2, 128, 128, 2), np.float32),
    }


class VisibilityTests(unittest.TestCase):
    def test_crossings_depend_on_order(self):
        field = np.zeros((128, 128, 2), np.float32)
        field[:, 70:, 0] = -4
        depth = np.full((128, 128), 10.0)
        depth[:, 70:] = 6
        a = ordered(overlap(field), depth)
        b = ordered(overlap(-field), depth)
        i = 16 * 32 + 16
        self.assertGreater(a["moving_depth"][i], a["static_depth"][i])
        self.assertGreater(a["static_depth"][i], b["moving_depth"][i])
        self.assertEqual(a["moving_depth"][i + 1], 0)
        self.assertGreater(a["reversed_depth"][i + 1], 0)

    def test_translation_and_uniform_range(self):
        field = np.full((128, 128, 2), [4.0, -2.5], np.float32)
        pressure = overlap(field)
        depth = np.full((128, 128), 8.0)
        np.testing.assert_array_equal(ordered(pressure, depth)["moving_depth"], 0)
        depth[:50, :] = 3
        scores = ordered(pressure, depth)
        np.testing.assert_allclose(scores["moving_depth"], scores["static_depth"])

    def test_object_and_self_occlusion(self):
        scene = still()
        scene["depth"][1, :20, :20] = 8
        scene["seg"][1, :10, :10] = 2
        scene["depth"][1, 30, 30] = 15
        scene["seg"][1, 30, 30] = 0
        blocked, groups, err, _, _ = _labels(scene, 0)
        self.assertEqual(blocked.sum(), 25)
        self.assertTrue(blocked[0] and groups["other"][0] and groups["strict"][0])
        self.assertTrue(blocked[4] and not groups["other"][4])
        self.assertFalse(groups["primary"][7 * 32 + 7])
        self.assertLess(err.max(), 1e-10)

    def test_camera_and_object_translation(self):
        scene = still()
        scene["pose"][1, 0] = 3
        scene["centers"][0, 1, 0] = 3
        expected, facing = _range(scene, 0, np.ones(len(POINTS), int))
        np.testing.assert_allclose(expected, 10)
        self.assertTrue(facing.all())
        scene["centers"][0, 1, 2] = 50
        _, facing = _range(scene, 0, np.ones(len(POINTS), int))
        self.assertFalse(facing.any())

    def test_no_lookahead_api(self):
        frame = np.full((128, 128, 3), 80, np.uint8)
        forecasts, _ = forecast(frame, frame)
        for values in forecasts.values():
            np.testing.assert_array_equal(values, 0)
        detector = detect(frame, frame + 20)
        np.testing.assert_allclose(detector["photometric"], 20)
        self.assertTrue((detector["combined"] > 0).all())
