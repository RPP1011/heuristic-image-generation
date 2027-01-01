"""Check geometry, blank controls, review separation and parent attachment."""

import json
import unittest

import numpy as np

from . import terrain_shape as land
from .coverage_study import support


class TestTerrain(unittest.TestCase):
    def test_boundary_follows_the_edge(self):
        gray = np.zeros((80, 160), "u1")
        gray[38:] = 200
        outline = land.edge(gray, 0.44)
        self.assertLessEqual(len(outline), 12)
        np.testing.assert_allclose(outline[:-2, 1], 38, atol=2)
        np.testing.assert_array_equal(outline[-2:], [[160, 80], [0, 80]])

    def test_uniform_and_periodic(self):
        for g in (
            np.full((80, 160), 158, "u1"),
            np.indices((110, 160)).sum(0).astype("u1") % 7 * 30,
            np.random.default_rng(0).integers(0, 255, (110, 160), "u1"),
        ):
            self.assertIsNone(land.detect(g))

    def test_resampled_noise_is_not_terrain(self):
        from .room_rules import search_frame

        rng = np.random.default_rng(30)
        for side in [128, 160, 320, 512]:
            im = rng.integers(0, 255, (side, side, 3), dtype="u1")
            self.assertIsNone(land.detect(search_frame(im)))

    def test_foreground_is_preserved(self):
        q = [[0, 0], [43, 0], [43, 14], [0, 14]]
        initial = [
            [{"role": "bus"}, q, "side"],
            [{"role": "bus_window", "parent": 0}, q, "aperture"],
        ]
        record = {"size": [160, 90], "selected": initial}
        outline = np.array([[0, 0.5], [1, 0.5], [1, 1], [0, 1]])
        proposed = (2.6, 1.5, outline)
        result = support(record, proposed)
        self.assertEqual(result["selected"][0][0]["role"], "road")
        self.assertEqual(result["selected"][2][0]["parent"], 1)
        self.assertEqual(initial[1][0]["parent"], 0)
        self.assertIs(support(result, proposed), result)
        for other in ["water", "floor"]:
            scene = {"size": [160, 90], "selected": [[{"role": other}, q, "other"]]}
            self.assertIs(support(scene, proposed), scene)
        trace = land.insert([], np.array([160, 90]), proposed, trace=True)
        self.assertEqual(trace[0][0]["role"], "ground")
        self.assertFalse(trace[0][2]["traffic_support"])

    def test_review_separation(self):
        fit, review, check = [
            set(json.loads((land.HERE / f"terrain_{suffix}.json").read_bytes()))
            for suffix in ("marks", "review", "check")
        ]
        self.assertEqual([len(fit), len(review), len(check)], [1200, 300, 216])
        self.assertFalse(fit & review or fit & check or check & review)
