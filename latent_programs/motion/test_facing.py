import json
import unittest
from types import SimpleNamespace

import numpy as np

from .facing import predict


def camera(x, y, z):
    return SimpleNamespace(center=np.array([x, y, z], float))


# Put the lattice anchor exactly at the world origin.
ORIGIN = np.full(3, -0.5 / 128)
PATH = "!808080/64"


def patch(dx, dy, dz, source=0):
    xyz = np.column_stack(np.broadcast_arrays(dx, dy, dz)) + 128
    cloud = np.zeros((len(xyz), 6), np.uint8)
    cloud[:, :3] = xyz
    cloud[:, 5] = 32 * source + 31
    return cloud


class FacingTest(unittest.TestCase):
    def test_plane_recovers_visible_side(self):
        x, y = np.mgrid[-6:7, -6:7].reshape(2, -1)
        cloud = patch(x, y, 0)
        cams = [camera(0.0, 0.0, 2.0)] * 8

        def run(t):
            return predict(cloud, ORIGIN, 1.0, cams, t, PATH)

        back, _ = run(camera(0, 0, -1))
        side, _ = run(camera(1, 0, 0))
        front, trace = run(camera(0, 0, 1))
        self.assertLess(back, side)
        self.assertLess(side, 0.5)
        self.assertGreater(front, 0.95)
        np.testing.assert_allclose(trace["normal"], [0, 0, 1], atol=1e-7)
        self.assertGreater(trace["planarity"], 0.8)
        json.dumps(trace, allow_nan=False)
        self.assertEqual((front, trace), run(camera(0, 0, 1)))

    def test_bent_surface_looks_away_from_material(self):
        x, y = np.mgrid[0:8, -5:6].reshape(2, -1)
        cloud = patch(x, y, 0)
        cams = [camera(0, 0, 1)] * 8
        away, _ = predict(cloud, ORIGIN, 1.0, cams, camera(-1, 0, 1), PATH)
        into, _ = predict(cloud, ORIGIN, 1.0, cams, camera(1, 0, 1), PATH)
        self.assertGreater(away, into)

    def test_sparse_falls_back_to_click_direction(self):
        cloud = patch([35], [0], [0])
        cams = [camera(0, 0, 1)] + [camera(1, 0, 0)] * 7
        score, trace = predict(cloud, ORIGIN, 1.0, cams, cams[0], PATH)
        self.assertEqual(score, 1)
        self.assertEqual(trace["planarity"], 0)
        self.assertEqual(trace["mass"], [0.0] * 8)
        json.dumps(trace, allow_nan=False)

    def test_source_direction_uses_neighbor_tags(self):
        cams = [camera(0, 0, 1), camera(1, 0, 0), camera(-1, 0, 0)] + [
            camera(0, 0, 1)
        ] * 5
        x = np.arange(-5, 6)

        def view(index):
            return predict(patch(x, 0, 0, index), ORIGIN, 1.0, cams, cams[1], PATH)[0]

        self.assertGreater(view(1), view(2))
