"""Synthetic invariances and visibility proxy checks. No clips required."""

import unittest

import numpy as np

from .occlude import _labels, collisions, metrics, predict, risk


class OcclusionTests(unittest.TestCase):
    def test_common_translation(self):
        motion = np.full((32, 32, 2), [4, -6], np.int8)
        colors = np.full((128, 128, 3), 18, np.uint8)
        result = risk(motion, -motion, colors)
        for k in ("collision", "cycle", "disagreement", "edge"):
            np.testing.assert_array_equal(result[k], 0)
        np.testing.assert_allclose(result["speed"], np.hypot(1, 1.5))

    def test_convergence_is_not_departure(self):
        v = np.zeros((32, 32, 2), np.float32)
        v[:, :16, 0] = 2
        v[:, 16:, 0] = -2
        c = collisions(v)
        self.assertGreater(c[16, 15], 1)
        self.assertEqual(c[16, 2], 0)
        np.testing.assert_array_equal(collisions(-v), 0)

    def test_ranking_ties(self):
        events = np.arange(10) < 3
        equal = metrics(np.zeros(10), events)
        self.assertAlmostEqual(equal["auc"], 0.5)
        self.assertAlmostEqual(equal["ap"], 0.3)
        self.assertAlmostEqual(equal["precision10"], 0.3)
        self.assertAlmostEqual(equal["recall10"], 0.1)
        perfect = metrics(events.astype(float), events)
        self.assertEqual(perfect["auc"], 1.0)
        self.assertEqual(perfect["ap"], 1.0)
        self.assertAlmostEqual(perfect["recall10"], 1 / 3)
        self.assertEqual(metrics((~events).astype(float), events)["auc"], 0.0)

    def test_proxy(self):
        labels = np.ones((2, 128, 128), np.uint8)
        labels[1, 4:18, 4:18] = 2
        labels[1, 30, 30] = 0
        flow = np.zeros((2, 128, 128, 2), np.float32)
        flow[0, 22, 22] = [-100, -100]
        scene = {"flow": flow, "seg": labels, "dynamic": np.array([False, True, True])}
        event, eligible, strict, objects = _labels(scene, 0)
        self.assertTrue(objects[1, 1] and not objects[7, 7])
        self.assertTrue(event[1, 1] and strict[1, 1])
        self.assertTrue(event[7, 7] and not strict[7, 7])
        self.assertFalse(eligible[5, 5])
        self.assertFalse(event[9, 9])

    def test_two_rgb_frames(self):
        flat = np.zeros((128, 128, 3), np.uint8)
        scores = predict(flat, flat)
        for value in scores.values():
            self.assertEqual(value.shape, (32, 32))
            self.assertTrue(np.isfinite(value).all())
        np.testing.assert_array_equal(scores["rule"], 0)
