"""Calibrated motion and direct color support with known answers."""

import unittest

import numpy as np

from . import arc_track, color_contributors, interval
from .test_locked import camera, cloud_at


class IntervalTest(unittest.TestCase):
    def setUp(self):
        self.o = np.array([0, 0, 2], "f")
        views = [camera(i * 2 * 1.6 / 90) for i in range(10)]
        patch = np.random.default_rng(11).integers(
            0, 256, size=(128, 128), dtype=np.uint8
        )
        patch = patch.repeat(2, axis=0).repeat(2, axis=1)
        self.gray = np.stack([np.roll(patch, 4 * i, axis=1) for i in range(10)])
        self.arcs = [(self.gray, views, np.arange(len(views)))] * 4
        self.cams = [views[0], views[-1]] * 4
        self.rgb = np.full((8, 128, 128, 3), 123, np.uint8)

    def test_positions_and_provenance(self):
        cloud = cloud_at([128, 128, 128])
        cloud[1, 5] |= 32
        cloud[2, 4] = 0
        original = cloud.copy()
        args = (cloud, self.o, 2, self.cams)
        obs = interval.track(*args, self.rgb, self.arcs)
        fixed, _, q, _, _ = interval.place(*args, obs)
        np.testing.assert_allclose(obs[:2, 2], 0.8, atol=0.005)
        np.testing.assert_allclose(fixed[:2, 2], 102, atol=1)
        self.assertEqual(q[2], 0)
        np.testing.assert_array_equal(fixed[2], original[2])
        np.testing.assert_array_equal(fixed[:, 3:], original[:, 3:])
        np.testing.assert_array_equal(cloud, original)
        with self.assertRaises(ValueError):
            interval.track(*args, self.rgb, self.arcs, stride=4)

    def test_prefix(self):
        xy = np.array([[63, 63], [120, 71], [126, 56]])
        actual = interval.follow(self.gray, xy, 15)
        expected = arc_track.trajectories(self.gray, xy, 15)
        np.testing.assert_allclose(actual, expected, atol=1e-4, equal_nan=True)
        self.assertTrue(np.isnan(actual[-1, 1:]).all())

    def test_four_equal_contributors(self):
        rec = color_contributors.measure(
            cloud_at([128] * 4), self.o, 2.0, [camera()], camera(), [(63, 63)]
        )
        row = rec["samples"][0]
        self.assertAlmostEqual(row["largest_share"], 0.25)
        self.assertEqual(row["n90"], 4)
        self.assertAlmostEqual(row["effective"], 4)
