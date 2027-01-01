"""Shape controls for the vertical three-lens signal detector."""

import unittest

import cv2 as cv
import numpy as np

from .traffic_shape import propose


def signal(active=0, shape="circle", housing=True, angle=0):
    g = np.full((160, 112), 196, "u1")
    if housing:
        cv.rectangle(g, (35, 25), (77, 135), 24, -1)
    for n, y in enumerate((44, 80, 116)):
        val = 207 if n == active else 68
        if shape == "circle":
            cv.circle(g, (56, y), 11, val, -1)
        elif shape == "crossbar":
            cv.rectangle(g, (39, y - 4), (73, y + 4), val, -1)
        elif shape == "single" and n == active:
            cv.circle(g, (56, y), 11, val, -1)
        elif shape == "square":
            cv.rectangle(g, (45, y - 11), (67, y + 11), val, -1)
    return cv.warpAffine(
        g, cv.getRotationMatrix2D((56, 80), angle, 1), (112, 160), borderValue=196
    )


class TrafficLightTest(unittest.TestCase):
    def test_active_position_and_roll(self):
        for active in range(3):
            for angle in (0, 8, -12):
                with self.subTest(active=active, angle=angle):
                    ((score, parts),) = list(propose(signal(active, angle=angle)))
                    ((name, q),) = parts
                    self.assertEqual(name, "traffic_light")
                    self.assertGreater(score, 0.5)
                    self.assertEqual(q.shape, (4, 2))
                    np.testing.assert_allclose(q.mean(0), [56, 80], atol=4)

    def test_requires_housing(self):
        self.assertEqual(list(propose(signal(housing=False))), [])

    def test_separates_repeated_straight_edges_and_a_single_bright_spot(self):
        for shape in ("crossbar", "single", "square"):
            with self.subTest(shape=shape):
                self.assertEqual(list(propose(signal(shape=shape))), [])

    def test_requires_active_light(self):
        self.assertEqual(list(propose(signal(active=-1))), [])

    def test_misaligned_lenses(self):
        g = signal()
        g[65:96, 35:78] = np.roll(g[65:96, 35:78], 10, axis=1)
        self.assertEqual(list(propose(g)), [])
