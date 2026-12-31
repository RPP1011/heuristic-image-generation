"""Visibility logic on known rays and counterfactual RGB changes."""

import json
import unittest

import numpy as np

from . import clearance, sightline
from .clearance_report import score
from .test_locked import camera, cloud_at


class ClearanceTest(unittest.TestCase):
    def test_only_between_camera_and_point(self):
        points = np.array(
            [[0, 0, -10], [0, 0, 1], [0, 0, 11], [0, 0, 7], [4, 0, 6]], float
        )
        key = np.zeros(3)
        cam = np.array([0, 0, 10])
        self.assertAlmostEqual(clearance.material(points, key, cam), 1 + np.exp(-0.5))
        with self.assertRaises(ValueError):
            clearance.material(points, key, key)

    def test_source_normalization(self):
        cloud = cloud_at([128] * 64)
        cloud[5:, 2] = 112
        o = np.array([0, 0, 2.0])
        src = [camera()] * 8
        path = "!808080/64"
        facing = sightline.pack([0, 0, -1])
        for target in [camera(), camera(0.5)]:
            trace = clearance.decide(cloud, o, 2, src, target, path, facing)
            if target.center[0] == 0:
                self.assertEqual(trace["log_ratio"], 0.0)
            else:
                self.assertGreater(trace["log_ratio"], 0.0)
            np.testing.assert_allclose(
                trace["scores"]["combined"] - trace["scores"]["radius"],
                0.6 * trace["log_ratio"],
            )
            json.dumps(trace, allow_nan=False)
        with self.assertRaises(ValueError):
            clearance.decide(cloud, o, 2, src, target, "!808080/16", facing)

    def test_hidden_then_visible_same_ids(self):
        cloud = cloud_at([128] * 96)
        original = cloud.copy()
        o = np.array([0, 0, 2.0])
        src = [camera()] * 8
        cmd = {"path": "!808080/64", "direction": sightline.pack([0, 0, -1])}
        other = camera()
        other.center[2] = 4
        other.rotation = np.diag([-1.0, 1.0, -1.0])
        first = clearance.draw(cloud, o, 2, src, src[0], cmd)
        second = clearance.draw(cloud, o, 2, src, other, cmd)
        last = clearance.draw(cloud, o, 2, src, src[0], cmd)
        self.assertTrue(first[2]["show"])
        self.assertFalse(second[2]["show"])
        self.assertTrue(np.any(first[0] != first[1]))
        np.testing.assert_array_equal(second[0], second[1])
        np.testing.assert_array_equal(first[1], last[1])
        self.assertEqual(first[2]["ids"], second[2]["ids"])
        np.testing.assert_array_equal(cloud, original)

    def test_gate_only_and_missing_tint(self):
        rows = []
        for j, vis in [(2, False), (5, True)]:
            values = dict.fromkeys(clearance.CUT, 1.0 if vis else -1.0)
            rgb = {"peak": 0, "local": 0}
            rows.append(
                {
                    "view": j,
                    "query": 0,
                    "visible": vis,
                    "old": rgb,
                    "new": rgb,
                    "original_scores": values,
                    "scores": values,
                }
            )
        sample = {
            "domain": "photo",
            "rows": rows,
            "views": [{key: {"ssim": 0, "mae": 0} for key in ("base", "tracked")}],
        }
        stats = score(sample)
        self.assertEqual(stats["counts"]["episodes"], 1)
        self.assertEqual(stats["rules"]["combined"]["gate"], 1.0)
        self.assertEqual(stats["rules"]["combined"]["success"], 0.0)
        rows[1]["new"] = {"peak": 8, "local": 8}
        self.assertEqual(score(sample)["rules"]["combined"]["success"], 1.0)
        rows[1]["view"] = 8
        self.assertEqual(score(sample)["counts"]["episodes"], 0)
