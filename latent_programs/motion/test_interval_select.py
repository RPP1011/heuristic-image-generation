import json
import unittest

import numpy as np

from . import interval_select, sightline, view3d


class TestSelect(unittest.TestCase):
    def setUp(self):
        cam = view3d.Camera(
            np.eye(3), np.zeros(3), np.array([200, 70]), np.full(2, 63.5), 0
        )
        self.cams = [cam] * 8
        self.cloud = np.zeros((112, 6), np.uint8)
        self.cloud[:, :3] = 128
        self.cloud[:, 5] = (np.arange(112) % 8) << 5
        self.cloud[16:64, 0] += 6
        self.cloud[64:, 1] += 8
        self.direction = sightline.pack([0, 0, -1])

    def select(self, z=2, path="!808080/64"):
        return interval_select.select(
            self.cloud, [0, 0, z], 2, self.cams, path, self.direction
        )

    def test_anisotropic_projection(self):
        before = self.cloud.copy()
        ids, trace = self.select()
        np.testing.assert_array_equal(ids, np.r_[0:16, 64:112])
        self.assertLess(trace["projected_mse_disks"], trace["nearest_mse_disks"])
        self.assertEqual(trace["overlap"], 16)
        json.dumps(trace, allow_nan=False)
        np.testing.assert_array_equal(ids, self.select()[0])
        np.testing.assert_array_equal(before, self.cloud)

    def test_behind_camera(self):
        ids, trace = self.select(z=-2)
        np.testing.assert_array_equal(ids, np.arange(64))
        self.assertEqual(trace["views"], [])

    def test_fixed_budget(self):
        with self.assertRaises(ValueError):
            self.select(path="!808080/63")
        self.cloud = self.cloud[:64]
        ids, _ = self.select()
        np.testing.assert_array_equal(np.sort(ids), np.arange(64))
        self.cloud = self.cloud[:63]
        with self.assertRaises(ValueError):
            self.select()
