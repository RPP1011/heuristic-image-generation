"""Check that the address and compact byte payload survive independent rendering."""

import unittest

import numpy as np

from . import crossing, drift, strip


class DriftTest(unittest.TestCase):
    def test_global_affine_and_local_shift(self):
        pts = np.random.default_rng(625).uniform(0, 128, (1024, 2))
        motions = pts @ np.array([[0.01, 0.02], [-0.012, 0.04]]) + [1, 2]
        shifted = motions.copy()
        shifted[:34] += [-8, 4]
        drift_field, _ = drift.camera_field(pts, shifted)
        np.testing.assert_allclose(drift_field, motions, atol=0.001)

    def test_pack_roundtrip_and_rate(self):
        n = 4096
        cloud, o, r, src = strip.layout(n)
        uv, _ = crossing.project(cloud, o, r, src[0])
        speed = np.zeros((n, 2), np.int8)
        speed[np.linalg.norm(uv - 64, axis=1) < 24, 0] = 24
        data = strip.pack(cloud, crossing.pack(speed))
        self.assertEqual(len(data), 36 + 3 * n)
        model = strip.read(data)
        np.testing.assert_array_equal(model.cloud, cloud)
        np.testing.assert_array_equal(model.speed, speed)
        a, x, trace = strip.inspect(model, 1, 5, 1, (20, -18, 6))
        b, y, other = strip.inspect(model, 1, 5, 0, (20, -18, 6))
        self.assertEqual(trace["ids"], other["ids"])
        self.assertEqual(len(set(trace["ids"])), 64)
        self.assertTrue(np.any(x != y))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(model.speed, speed)
        with self.assertRaises(ValueError):
            strip.read(data[:-1] + bytes([data[-1] ^ 1]))
        cloud[3, 0] += 1
        with self.assertRaises(ValueError):
            strip.pack(cloud, crossing.pack(speed))
