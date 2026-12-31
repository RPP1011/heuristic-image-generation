"""Synthetic regression tests of tree topology, transforms and surface scoring."""

import unittest

import numpy as np

from .cohesion import POINTS, WEIGHTS, measure, table, target
from .parts import hierarchy, shared, square
from .probes import clicks
from .program import Command, Scene, colors
from .surface import project_tracks
from .transfer import footprint
from .view3d import Camera


class PartsTests(unittest.TestCase):
    def test_table(self):
        with np.load(WEIGHTS) as data:
            counts = data["counts"]
            self.assertTrue((counts[0] >= counts[1]).all())
            self.assertEqual(len(data["ids"]), 10)
            np.testing.assert_array_equal(data["prob"], table(counts))
            self.assertEqual(data["prob"].nbytes, 432)

    def test_uniform(self):
        f = np.full((128, 128, 2), 1.0, dtype="f")
        fields = (f, -f)
        v, e = measure(fields, POINTS)
        np.testing.assert_array_equal(e, 0)
        np.testing.assert_array_equal(shared(POINTS, v, e, square()), v)
        good, split = target([fields] * 2)
        self.assertTrue(good.any())
        self.assertFalse(split.any())

    def test_hierarchy(self):
        tree, nodes, groups = hierarchy(np.ones(1984))
        self.assertEqual(tree.shape, (1023, 2))
        self.assertTrue(np.all(tree < np.arange(1024, 2047)[:, None]))
        self.assertEqual(nodes.shape, (1024,))
        self.assertTrue(all(i in cells for i, cells in enumerate(groups)))

    def test_surface(self):
        # An initially fronto-parallel plane with a 0.1 world-unit shift at z=-10.
        grid = np.indices((128, 128)).transpose(1, 2, 0)
        d = 10 * np.sqrt(1 + np.sum(((grid - 63.5) / 100) ** 2, -1))
        q = np.tile([1, 0, 0, 0], (2, 1))
        s = {
            "seg": np.ones((2, 128, 128), np.uint8),
            "focal": 100,
            "quat": q,
            "pose": np.zeros((2, 3)),
            "depth": np.stack([d, d]),
            "attitudes": q[None],
            "centers": np.array([[[0, 0, 0], [0.1, 0, 0]]]),
        }
        uv, visible, _ = project_tracks(s, 0, 1)
        np.testing.assert_allclose(uv[0], POINTS + [1, 0], atol=1e-6)
        self.assertTrue(visible.all())

    def test_program(self):
        cloud = np.zeros((8, 6), np.uint8)
        cloud[:, 0] = np.arange(8) * 2
        cloud[:, 1:3] = 64
        scene = Scene(cloud)
        first = scene.select("0").copy()
        out = scene.execute(
            [Command("0", degrees=(0, 0, 180)), Command("00", tint=(8, 2, 1))]
        )
        np.testing.assert_array_equal(out[:4, 0], [6, 4, 2, 0])
        np.testing.assert_array_equal(colors(out)[:2], [[8, 2, 1]] * 2)
        np.testing.assert_array_equal(out[4:], cloud[4:])
        np.testing.assert_array_equal(scene.select("0"), first)
        np.testing.assert_array_equal(scene.execute([]), cloud)
        with self.assertRaises(ValueError):
            scene.execute([Command("0", shift=(-50, 0, 0))])
        with self.assertRaises(ValueError):
            scene.select("bad")

    def test_probes(self):
        cam = Camera(
            np.eye(3), np.zeros(3), np.array([80.0, 80.0]), np.array([63.5, 63.5]), 0.0
        )
        xyz = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [0.3, 0.0, 2.0]])
        matches = clicks(xyz, cam, [cam, cam], 2.0)
        self.assertEqual(len(matches), 2)
        scene = Scene(
            np.array([[128, 128, 128, 0, 0, 0], [135, 128, 128, 0, 0, 0]], np.uint8)
        )
        node, i, _ = scene.pick(
            np.array([0, 0, 2]), 2, cam, np.array([63, 63]), budget=1
        )
        self.assertEqual(i, 0)
        self.assertIn(i, scene.select(node))

    def test_missing(self):
        a = np.zeros((128, 128, 3), np.uint8)
        b = a.copy()
        b[5, 4, 0] = 255
        self.assertEqual(footprint(a, b, [4, 5])["error"], 0)
        self.assertEqual(footprint(a, a, [4, 5])["error"], 128)

    def test_nearest(self):
        base = np.zeros((5, 6), np.uint8)
        base[:, 0] = [2, 5, 1, 8, 7]
        scene = Scene(base)
        np.testing.assert_array_equal(scene.select("@1/2"), [1, 4])
        with self.assertRaises(ValueError):
            scene.select("@0/0")

    def test_repeated_times(self):
        from .real import _locations

        stamps = np.array([0, 1, 2, 2, 3, 4])
        np.testing.assert_array_equal(_locations(stamps, 3), [0, 2, 5])
        with self.assertRaises(ValueError):
            _locations(stamps, 6)
