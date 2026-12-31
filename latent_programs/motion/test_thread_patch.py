"""Toy RGB scenes for the offline click tracker."""

import json
import unittest

import numpy as np

from .thread_patch import TIMES, track


class TestPatch(unittest.TestCase):
    def test_recover_across_gap(self):
        rng = np.random.default_rng(555)
        background = rng.integers(35, 105, (128, 128, 3), np.uint8)
        images = np.repeat(background[None], 8, axis=0)
        block = rng.integers(50, 255, (13, 13, 3), np.uint8)
        visible = [0, 1, 2, 5, 6, 7]
        for j in visible:
            x = 16 + 4 * TIMES[j]
            images[j, 48:61, x : x + 13] = block
        xy, logs = track(images, [[34, 54]], return_details=True)
        self.assertEqual(xy.shape, (1, 8, 2))
        np.testing.assert_allclose(xy[0, visible, 0], 22 + 4 * TIMES[visible], atol=1)
        np.testing.assert_allclose(xy[0, visible, 1], 54, atol=1)
        self.assertIsNone(logs[0][1])
        self.assertEqual(len(logs[0]), 8)
        json.dumps(logs, allow_nan=False)

    def test_blank_frame_maintains_clicks(self):
        images = np.zeros((8, 128, 128, 3), np.uint8)
        clicks = np.array([[0, 0], [127, 127], [42.125, 13.16]])
        expected = np.repeat(clicks[:, None], 8, axis=1)
        np.testing.assert_array_equal(track(images, clicks), expected)
        self.assertEqual(track(images, clicks[:0]).shape, (0, 8, 2))

    def test_invalid(self):
        images = np.zeros((8, 128, 128, 3), np.uint8)
        for case in ([[2, np.nan]], [[10, 130]], [100], [[-1, 3]]):
            with self.assertRaises(ValueError):
                track(images, case)
        with self.assertRaises(ValueError):
            track(images[1:], [[12, 15]])
