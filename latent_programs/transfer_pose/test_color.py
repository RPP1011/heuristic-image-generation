"""Synthetic checks of the RGB-only calibrated pose reader."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import color


class TestColor(unittest.TestCase):
    def setUp(self):
        self.poses = np.eye(4)[None]
        self.model = {
            "points": np.array(
                [[0.15, 0.10, -2.01], [-0.11, 0.21, -1.9], [0.01, -0.069, -1.96]]
            ),
            "masks": np.array([[True, True, True], [True, False, True]]),
            "parent": np.array([-1, 0]),
            "codes": np.array([[0, 110, 0, 0, 0, 11], [0, 0, 210, 30, 0, 0]]),
        }

    def test_integer_principal(self):
        uv, _ = color.project(
            np.array([[0, 0, -2], [0.5, 0.25, -2]]), self.poses, 80, 192
        )
        np.testing.assert_allclose(uv[0], [[96, 95], [116, 85]])

    def test_field(self):
        im = np.full((1, 64, 64, 3), 247, np.uint8)
        im[0, 20:40, 20:40] = 77
        field = color.silhouettes(im)
        d, gx, gy = color.sample(field, np.array([[[30.2, 30.5], [15.5, 25.3]]]))
        np.testing.assert_allclose(d, [[0, 4.5]])
        np.testing.assert_allclose(gx, [[0, -1]])
        np.testing.assert_allclose(gy, [[0, 0]])

    def test_nested_gradient(self):
        rig = color.rig_subset(self.model)
        field = np.random.default_rng(257).uniform(0, 5, (1, 64, 64))

        def fun(q):
            return color.loss(q, rig, field, self.poses, 45)

        q = np.array([0.29, 0.64])
        eps = 1e-6
        numeric = [(fun(q + e)[0] - fun(q - e)[0]) / (2 * eps) for e in np.eye(2) * eps]
        np.testing.assert_allclose(fun(q)[1], numeric, atol=1e-5)

    def test_no_passive_depth_or_references(self):
        # A single translating sample has an exact one-pixel target at control 0.5.
        model = {
            "points": np.array([[0.0, 0.0, -1.0]]),
            "masks": np.ones((1, 1), bool),
            "parent": np.array([-1]),
            "codes": np.array([[0, 0, 0, 200, 0, 0]]),
        }
        rgb = np.full((11, 1, 64, 64, 3), 230, np.uint8)
        rgb[:, :, 31, 37] = 0
        rgb[3, 0, 31, 37] = 230
        rgb[3, 0, 31, 40] = 0
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(color, "select", return_value=(model, None)),
        ):
            root = Path(path)
            np.savez(root / "toy_rgb.npz", rgb=rgb)
            np.savez(root / "toy_sensor.npz", poses=self.poses, focal=50.0)
            row = color.read("toy", root)
        expected = np.full((11, 1), 0.5)
        expected[3] = 0.8
        np.testing.assert_allclose(np.array(row["codes"]) / 255, expected, atol=1 / 255)

    def test_additive_uses_same_samples_and_distinct_geometry(self):
        tree = color.rig_subset(self.model)
        flat = color.rig_subset(self.model, mode="add")
        np.testing.assert_array_equal(tree.x, flat.x)
        np.testing.assert_array_equal(tree.mask, flat.mask)
        a = np.array([0.7, 0.5])
        expected = tree.forward(a * [1, 0]) + tree.forward(a * [0, 1]) - tree.x
        np.testing.assert_allclose(flat.forward(a), expected, atol=1e-12)
        self.assertGreater(np.max(np.abs(flat.forward(a) - tree.forward(a))), 1e-4)

    def test_add_cli(self):
        with (
            patch("sys.argv", ["color", "--add", "--dev"]),
            patch.object(color, "read") as read,
            patch.object(color, "evaluate"),
        ):
            color.main()
            self.assertEqual(read.call_count, len(color.DEV))
            for name in color.DEV:
                read.assert_any_call(name, color.FRESH, mode="add")

    def test_reject_future(self):
        with self.assertRaises(ValueError):
            color.predict(
                self.model, np.zeros((12, 1, 64, 64, 3), np.uint8), self.poses, 45
            )
