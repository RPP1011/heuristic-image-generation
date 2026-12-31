"""Synthetic parallax and visibility tests for the one-click program."""

import json
import unittest

import numpy as np

from . import anchor, arc_track
from .orbit_eval import responses
from .test_ray_match import rig


class FitTest(unittest.TestCase):
    def test_prefix(self):
        _, cams = rig()
        pos = np.array([[0.0, 0.0, 1.0], [0.08, 0.0, 1.2]])
        observations = np.stack([c.project(pos)[0] for c in cams])
        observations[6:, 1] = np.nan
        depth, quality, rms, _, last = arc_track.solve(
            observations, cams, np.array([0, 0, 1.1]), 1.5
        )
        np.testing.assert_allclose(depth, [1 / 1.5, 1.2 / 1.5], atol=1e-6)
        self.assertTrue(np.all(quality > 10))
        self.assertLess(float(np.max(rms)), 1e-5)
        self.assertLessEqual(last[1], 5)

    def test_rotation_without_translation(self):
        _, cams = rig()
        pt = np.array([[0.0, 0.0, 1.0]])
        for i, cam in enumerate(cams):
            c, s = np.cos(i * 0.03), np.sin(i * 0.03)
            cam.rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            cam.center[:] = 0
        _, quality, _, _, _ = arc_track.solve(
            np.stack([c.project(pt)[0] for c in cams]), cams, pt[0], 1
        )
        self.assertEqual(quality.item(), 0)

    def test_no_texture(self):
        _, cams = rig()
        clip = np.zeros((8, 128, 128), np.uint8)
        paths = ["!000000/64", "!bbbbbb/64"]
        results = arc_track.estimates(
            clip, cams, np.array([0.0, 0.0, 1.0]), 1.0, [[0, 0], [64, 66]], paths
        )
        for row, path in zip(results, paths, strict=True):
            for output, trace in row.values():
                self.assertEqual(output, path)
                self.assertTrue(trace["fallback"])
        with self.assertRaises(ValueError):
            arc_track.estimates(clip, cams[:-1], np.ones(3), 1.0, [[5, 3]], paths[:1])

    def test_batch_independence_and_scene_scale(self):
        _, cams = rig()
        rgb = np.random.default_rng(127).integers(0, 256, (512, 512), dtype=np.uint8)
        for i, cam in enumerate(cams):
            cam.center[0] = 0.04 * i
        gray = np.stack([np.roll(rgb, 16 * i, axis=1) for i in range(len(cams))])
        o = np.array([0.0, 0.0, 1.1])
        clicks = np.array([[64.0, 64.0], [12.0, 25.0]])
        paths = ["!123456/64"] * 2
        a = arc_track.estimates(gray, cams, o, 1, clicks, paths)[0]
        b = arc_track.estimates(gray, cams, o, 1, clicks[:1], paths[:1])[0]
        self.assertEqual(a["pooled"][0], b["pooled"][0])
        self.assertFalse(a["pooled"][1]["fallback"])
        self.assertAlmostEqual(a["pooled"][1]["relative_depth"], 1, delta=0.01)
        json.dumps(a, allow_nan=False)

    def test_guided_decline(self):
        _, cams = rig()
        origin = np.array([0.0, 0.0, 1.1])
        points = np.array([[0.0, 0.0, 1.0]])
        projections = [
            (cam.project(points)[0], np.array([j != 5])) for j, cam in enumerate(cams)
        ]
        trace = {
            "click": [64, 64],
            "paths": {"front": "!444444/64"},
            "choices": {"next": 1, "chosen": 4, "hidden": 5},
        }
        r = responses(cams, points, origin, 1, trace, projections)
        self.assertFalse(r["next"]["accepted"])
        self.assertTrue(r["chosen"]["accepted"])
        self.assertEqual(r["chosen"]["path"], anchor.center(points[0], origin, 1))
        self.assertFalse(r["hidden"]["accepted"])
        self.assertEqual(r["hidden"]["path"], trace["paths"]["front"])
        self.assertIsNone(r["hidden"]["second"])
