"""Check the persistent address and distinguish depth from image position."""

import json
import unittest

import numpy as np

from . import anchor, short_arc
from .pair_click import triangulate
from .program import Command, Scene
from .test_ray_match import rig


class AddressTest(unittest.TestCase):
    def test_lattice(self):
        cloud = np.array(
            [
                [127, 128, 129, 0, 0, 31],
                [129, 128, 129, 0, 0, 31],
                [128, 128, 129, 0, 0, 31],
                [250, 100, 100, 0, 0, 31],
            ],
            np.uint8,
        )
        scene = Scene(cloud)
        path = anchor.center(np.array([0.5, 0.5, 1.5]), np.zeros(3), 128, 2)
        self.assertEqual(path, "!808081/2")
        np.testing.assert_array_equal(scene.select(path), [2, 0])
        moved = scene.execute(
            [Command(path, shift=(10, 0, 0)), Command(path, tint=(1, 2, 3))]
        )
        np.testing.assert_array_equal(moved[:, 0], [137, 129, 138, 250])
        np.testing.assert_array_equal(moved[:, 4], [67, 0, 67, 0])
        np.testing.assert_array_equal(scene.base, cloud)
        for bad in ("!123/2", "!xyz000/1", "!000000/0", "!000000/5", "!000000/-1"):
            with self.assertRaises(ValueError):
                scene.select(bad)

    def test_front_and_median(self):
        _, cams = rig()
        origin = np.array([0.0, 0.0, 1.0])
        cloud = np.array(
            [[128, 128, k, 0, 0, 31] for k in [110, 120, 130, 140, 150]], np.uint8
        )
        args = cloud, origin, 1, cams[0]
        _, front = anchor.vote(*args, [64, 64])
        _, median = anchor.vote(*args, [64, 64], quantile=0.5)
        self.assertLess(front["depth"], median["depth"])
        self.assertEqual(front["winner"], 0)
        self.assertEqual(median["winner"], 2)
        _, empty = anchor.vote(*args, [2, 2])
        self.assertEqual(empty["fallback"], "plane")
        json.dumps([front, median, empty], allow_nan=False)
        with self.assertRaises(ValueError):
            anchor.vote(*args, [np.nan, 0])

    def test_parallax_and_abstention(self):
        _, cams = rig()
        for cam in cams:
            cam.center *= 1.5
        scene = np.array([0.0, 0.0, 1.0])
        prior = np.array([0.0, 0.0, 1.12])
        path = np.stack([cam.project(scene)[0] for cam in cams])
        found, trace = short_arc.refine(path, cams, prior, 1, prior)
        self.assertTrue(trace["accepted"])
        np.testing.assert_allclose(found, scene, atol=0.002)
        for subset, track in [
            (cams[:2], path[:2]),
            ([cams[0]] * 8, np.repeat(path[:1], 8, axis=0)),
        ]:
            found, trace = short_arc.refine(track, subset, prior, 1, prior)
            self.assertFalse(trace["accepted"])
            np.testing.assert_array_equal(found, prior)

    def test_two_clicks(self):
        _, cams = rig()
        xyz = np.array([0.02, -0.09, 1.0])
        a, b = cams[0], cams[5]
        u, v = a.project(xyz)[0], b.project(xyz)[0]
        origin = np.array([0, 0, 1.15])
        path, info = triangulate(a, b, u, v, origin, 1)
        self.assertEqual(path, anchor.center(xyz, origin, 1))
        self.assertLess(info["gap"], 1e-5)
        for second, pixel in [
            (a, u),
            (b, v + [0, 36]),
            (b, v + [-60, 0]),
            (b, [-1, 40]),
        ]:
            with self.assertRaises(ValueError):
                triangulate(a, second, u, pixel, origin, 1)

    def test_track(self):
        frames, _ = rig()
        clip = [np.roll(frames[0], j, axis=1) for j in range(6)]
        path = short_arc.follow(clip, [64, 64])
        np.testing.assert_allclose(path[:, 0], 64 + np.arange(6), atol=0.1)
        self.assertEqual(len(short_arc.follow(np.zeros_like(clip), [64, 64])), 1)
