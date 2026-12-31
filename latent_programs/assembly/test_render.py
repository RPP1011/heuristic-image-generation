"""No dataset files are needed for these checks."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np

from . import render


class TestRender(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(-0.4, 0.4, 40), np.linspace(-0.6, 0.6, 50))
        self.xyz = np.stack((x, y, 0.1 * x * y), axis=-1).reshape(-1, 3)

    def test_axes_and_constant_magnification(self):
        cam = render.camera(0, 0)
        uv, z = cam.project(np.array([[0, 0, 0], [1, 1, 0], [1, 1, 1]]))
        np.testing.assert_allclose(uv, [[63.5, 63.5], [98.5, 28.5], [98.5, 28.5]])
        np.testing.assert_allclose(z, [3, 3, 2])
        np.testing.assert_allclose(render.camera(90, 0).center, [3, 0, 0], atol=1e-12)

    def test_cube_extremes(self):
        corners = np.array(list(itertools.product((-1, 1), repeat=3)))
        for j, cam in enumerate(render.CAMERAS):
            uv, z = cam.project(corners)
            self.assertTrue(((uv > 0) & (uv < 127)).all() and (z > 0).all())
            result, mask = render.view(corners, j)
            self.assertTrue(mask.any())
            self.assertEqual(result.shape, (128, 128, 3))
            self.assertEqual(result.dtype, np.uint8)
            self.assertEqual(mask.shape, (128, 128))
            self.assertEqual(mask.dtype, np.bool_)

    def test_edit_has_no_effect_on_geometry_or_groups(self):
        selected = self.xyz[:, 0] > 0
        with patch.object(render, "render", wraps=render.render) as recorder:
            for j in range(3):
                original, a = render.view(self.xyz, j)
                edited, b = render.view(self.xyz, j, selected)
                np.testing.assert_array_equal(a, b)
                self.assertTrue((original != edited).any())
                self.assertFalse(recorder.call_args.args[3].any())

    def test_scores(self):
        self.assertEqual(render.score(self.xyz, self.xyz), {"iou": 1.0, "rgb": 0.0})
        changed = render.score(self.xyz, self.xyz + [0.45, 0, 0])
        self.assertLess(changed["iou"], 1)
        self.assertGreater(changed["rgb"], 0)

    def test_reject_invalid_input(self):
        with self.assertRaises(ValueError):
            render.view(self.xyz, -1)
        with self.assertRaises(ValueError):
            render.view(self.xyz, 0, np.array([True]))
        with self.assertRaises(ValueError):
            render.view([[0, np.inf, 0]], 1)
