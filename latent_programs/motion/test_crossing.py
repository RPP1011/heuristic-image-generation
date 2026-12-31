"""Synthetic motion tests with known camera, group and gating outcomes."""

import unittest

import numpy as np

from . import crossing, crossing_gate, crossing_groups, crossing_plane
from .test_locked import camera, cloud_at


class TestMotion(unittest.TestCase):
    def test_byte_dictionary(self):
        ids = np.arange(256, dtype=np.uint8)
        valid = ids[(ids < 240) & ((ids & 15) != 15)]
        self.assertEqual(len(valid), 225)
        np.testing.assert_array_equal(crossing.pack(crossing.unpack(valid)), valid)
        np.testing.assert_array_equal(
            crossing.unpack(np.array([119], np.uint8)), [[0, 0]]
        )
        with self.assertRaises(ValueError):
            crossing.unpack(np.array([0x7F], np.uint8))
        np.testing.assert_array_equal(
            crossing.pack(np.array([[-128, 127]], np.int8)), [14]
        )

    def test_signed_motion_and_budget(self):
        original = cloud_at([128, 128, 128])
        original[:, 5] = [63, 95, 255]
        cloud = original.copy()
        speed = np.array([[8, 0]] * 3, np.int8)
        o = np.array([0, 0, 2.0])
        cams = [camera()] * 8
        moved, g = crossing.move(cloud, speed, cams, o, 2, 5)
        before = crossing.project(cloud, o, 2, cams[0])[0]
        after = crossing.project(moved, o, 2, cams[0])[0]
        np.testing.assert_allclose((after - before)[:, 0], [2, -2, -4], atol=0.36)
        np.testing.assert_array_equal(cloud, original)
        np.testing.assert_array_equal(moved[:, 3:], cloud[:, 3:])
        timed, g2 = crossing.move(cloud, speed, cams, o, 2, 5, mode="time")
        np.testing.assert_array_equal(g, g2)
        np.testing.assert_array_equal(cloud, timed)
        self.assertEqual(g[0], g[1])
        self.assertGreater(g[0], g[-1])
        with self.assertRaises(ValueError):
            crossing.move(cloud, speed, cams, o, 2, 5, tau=0)

    def test_rgb_stationary(self):
        frame = np.random.default_rng(543).integers(
            256, size=(128, 128, 3), dtype=np.uint8
        )
        images = np.repeat(frame[None], 8, axis=0)
        cloud, o, r, cams = crossing_plane.encode(images, 4203)
        self.assertEqual(cloud.shape, (4203, 6))
        speed = crossing.measure(images, cams, o, r, cloud)
        np.testing.assert_array_equal(speed, 0)
        np.testing.assert_array_equal(
            crossing.move(cloud, speed, cams, o, r, 17)[0], cloud
        )

    def test_two_overlapping_groups(self):
        cloud = cloud_at([128, 130, 132, 134, 136, 138, 140, 142] * 2)
        speed = np.array([[16, 0]] * 8 + [[-8, 0]] * 8, np.int8)
        o = np.array([0, 0, 2.0])
        found = crossing_groups.propose(cloud, speed, o, 2, camera(), 0)
        np.testing.assert_array_equal(found["ids"], np.arange(8))
        self.assertLess(len(set(found["ids"]) & set(found["nearest"])), 8)
        self.assertIsNone(crossing_groups.propose(cloud, speed, o, 2, camera(), 1))

    def test_group_abstentions_count_as_zero(self):
        from .crossing_report import groups

        positive = {
            "count": 8,
            "dynamic": True,
            "instance": 5,
            "motion": 1,
            "initial": 1,
            "fixed": 0,
            "near_initial": 1,
            "near_motion": 0,
        }
        miss = {"group": None}
        report = groups(
            [
                {"views": [{"group": positive}, miss]},
                {"views": [miss, miss]},
            ]
        )
        self.assertEqual(report["queries"], 4)
        self.assertEqual(report["groups"], 1)
        self.assertEqual(report["means"]["motion"], 0.25)
        self.assertEqual(report["diff"]["motion-fixed"]["n"], 2)

    def test_crossing_toward_edit(self):
        origin = np.array([0, 0, 2.0])
        a, b = cloud_at([120]), cloud_at([128])
        args = (
            np.array([[16, 0]], np.int8),
            np.ones(1),
            origin,
            2.0,
            camera(),
            5,
            [{"path": "!808080/64"}],
            ["00" * 8],
        )
        hit = crossing_gate.evidence(a, b, *args)[0]
        miss = crossing_gate.evidence(b, a, *args)[0]
        self.assertEqual(hit["strongest"], 0)
        self.assertIsNone(miss["strongest"])
        self.assertGreater(hit["risk"]["crossing"], crossing_gate.CUT["crossing"])
        self.assertEqual(miss["risk"]["crossing"], 0)
