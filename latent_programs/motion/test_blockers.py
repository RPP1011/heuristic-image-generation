"""Synthetic target-ray occlusions and ranking checks."""

import json
import unittest

import numpy as np

from .blockers import buffer, predict, summarize
from .view3d import Camera


class BlockerTest(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(
            np.eye(3), np.zeros(3), np.array([90, 90]), np.array([63.5, 63.5]), 0
        )
        self.origin = np.array([0.0, 0.0, 2.0])
        self.args = (self.origin, 2.0, [self.cam] * 8, self.cam, "!808080/64")

    def test_depth_order(self):
        scores = []
        for z in (104, 128, 152):
            cloud = np.array(
                [[128, 128, z, 0, 0, 31], [127, 128, z, 0, 0, 63]], np.uint8
            )
            value, trace = predict(cloud, *self.args)
            json.dumps(trace, allow_nan=False)
            self.assertEqual(trace["sources"], 2)
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1)
            scores.append(value)
        self.assertLess(scores[0], 0.5)
        self.assertGreater(scores[1], 0.5)
        self.assertGreater(scores[2], scores[1])

    def test_isolated_bad_depth(self):
        cloud = np.array(
            [
                [128, 128, 105, 0, 0, 0],
                [128, 128, 128, 0, 0, 31],
                [127, 128, 128, 0, 0, 63],
            ],
            np.uint8,
        )
        self.assertGreater(predict(cloud, *self.args)[0], 0.5)
        self.assertLess(buffer(cloud, self.origin, 2.0, self.cam, "!808080/64"), 0.5)

    def test_unchanged_by_paint(self):
        cloud = np.array(
            [[128, 128, 120, 0, 0, 63], [127, 128, 128, 0, 0, 31]], np.uint8
        )
        score = predict(cloud, *self.args)[0]
        cloud[:, 3:5] = [127, 255]
        self.assertAlmostEqual(score, predict(cloud[::-1], *self.args)[0])

    def test_clear_ray_and_out_of_camera(self):
        cloud = np.array([[25, 24, 117, 0, 0, 31]], np.uint8)
        self.assertEqual(predict(cloud, *self.args)[0], 1)
        self.assertEqual(predict(cloud, *self.args[:-1], "!ffff01/64")[0], 0)

    def test_tied_auc(self):
        s = summarize([0.2, 0.5, 0.5, 0.8], [False, False, True, True])
        self.assertEqual(s["auc"], 0.875)
        self.assertEqual(s["predicted_visible"], 0.75)
        self.assertEqual(s["visible_recall"], 1)
        self.assertEqual(s["hidden_accepted"], 0.5)
