"""Positive and counterfactual tests for inset-supported wall geometry."""

import unittest

import cv2 as cv
import numpy as np

from . import corner_shape, interior_shape
from .test_corner_shape import _scene as corner


def _room(x=54, foot=78):
    y, u = np.indices((120, 160))
    gray = np.full(y.shape, 163, "u1")
    gray[16:60, x : x + 48] = 31
    picture = np.where((u // 6 + y // 5) % 2, 70, 201)
    gray[19:57, x + 3 : x + 45] = picture[19:57, x + 3 : x + 45]
    gray[foot:] = np.where((u[foot:] // 8 + y[foot:] // 7) % 2, 52, 80)
    return gray


class InteriorShapeTest(unittest.TestCase):
    def _single_wall(self, gray):
        [(score, [(role, polygon)])] = interior_shape.propose(gray)
        self.assertEqual(role, "wall")
        self.assertTrue(0 < score <= 1)
        self.assertTrue(3 <= len(polygon) <= 12)
        self.assertTrue(np.all((polygon >= 0) & (polygon <= gray.shape[::-1])))
        return polygon

    def test_backing_plane_extends_behind_frame(self):
        for x in (18, 74):
            scene = _room(x)
            self.assertEqual(list(corner_shape.propose(scene)), [])
            for gray in (scene, 255 - scene, cv.GaussianBlur(scene, (3, 3), 0.65)):
                polygon = self._single_wall(gray)
                np.testing.assert_allclose(polygon[:2], [[0, 0], [160, 0]])
                np.testing.assert_allclose(polygon[2:, 1], 78, atol=3)
                self.assertGreater(
                    cv.pointPolygonTest(polygon.astype("f"), (x + 24, 35), False), 0
                )

    def test_intervening_upright_and_foreground_bound_the_wall(self):
        for edge, foot in [(20, 68), (40, 85)]:
            gray = _room(foot=foot)
            gray[:, :edge] = 94
            wall = self._single_wall(gray)
            flip = self._single_wall(cv.flip(gray, 1))
            self.assertAlmostEqual(wall[0, 0], edge, delta=3)
            self.assertAlmostEqual(flip[1, 0], 160 - edge, delta=3)
            for plane in (wall, flip):
                np.testing.assert_allclose(plane[2:, 1], foot, atol=3)

    def test_requires_frame_and_exposed_surface(self):
        blank = _room()
        blank[19:57, 57:99] = 81
        unframed = _room()
        unframed[:75] = 163
        busy = _room()
        y, x = np.indices((60, 49))
        busy[:60, :49] = np.where((x // 3 + y // 5) % 2, 48, 200)
        for frame in (blank, unframed, busy, _room()[:32]):
            self.assertEqual(list(interior_shape.propose(frame)), [])

    def test_preserve_corner_planes(self):
        scene = corner()
        earlier = list(corner_shape.propose(scene))
        result = list(interior_shape.combined(scene))
        self.assertEqual(len(result), len(earlier))
        for (_, before), (_, after) in zip(earlier, result):
            np.testing.assert_array_equal(before[0][1], after[0][1])
