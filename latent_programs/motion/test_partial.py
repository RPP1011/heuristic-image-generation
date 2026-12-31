import json
import unittest

import numpy as np

from .partial import prepare
from .view3d import Camera


def run(cloud):
    cam = Camera(
        np.eye(3),
        np.array([0.0, 0.0, -1.0]),
        np.array([128.0, 128.0]),
        np.array([64.0, 64.0]),
        0.0,
    )
    score, trace = prepare(
        np.asarray(cloud, np.uint8), np.full(3, -0.5 / 128), 1.0, [cam] * 8, cam
    )
    json.dumps(trace, allow_nan=False)
    return score, trace


def plane(z, confidence=31):
    return [
        [x, y, z, 0, 0, confidence] for x in range(126, 131) for y in range(126, 131)
    ]


class PartialTest(unittest.TestCase):
    def test_front_behind_and_isolated(self):
        back = [[128, 128, 140, 0, 0, 31]]
        clear, _ = run(plane(128))
        np.testing.assert_array_equal(clear, np.zeros(len(clear)))
        blocked, _ = run(plane(128) + back)
        self.assertGreater(blocked[-1], 0.9)
        self.assertLess(blocked[:-1].max(), 0.001)
        isolated, _ = run([plane(128)[12]] + back)
        self.assertLess(isolated[-1], 0.01)

    def test_no_blocking_across_large_pixel_gaps(self):
        scores, _ = run(plane(128) + [[153, 128, 140, 0, 0, 31]])
        self.assertEqual(scores[-1], 0.0)

    def test_invariant_to_order_and_recoloring(self):
        cloud = np.array(plane(128) + [[128, 128, 144, 0, 0, 31]], np.uint8)
        scores, _ = run(cloud)
        cloud[:, 3:5] = 255
        reversed_scores, _ = run(cloud[::-1])
        np.testing.assert_allclose(scores, reversed_scores[::-1], atol=1e-6)

    def test_small_input(self):
        scores, trace = run([[128, 128, 128, 0, 0, 31], [255, 255, 128, 0, 0, 31]])
        np.testing.assert_array_equal(scores, [0, 1])
        self.assertEqual(trace["outside"], 1)
        scores, _ = run(np.empty((0, 6), np.uint8))
        self.assertEqual(len(scores), 0)
