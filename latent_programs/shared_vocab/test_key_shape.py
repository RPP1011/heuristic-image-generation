"""Structural and geometric controls for keyboard and individual key proposals."""

import unittest

import cv2 as cv
import numpy as np

from .key_shape import propose


def keyboard(pitch=6, angle=0, stagger=True):
    """A five-row casing on a desk with different objects on the far side."""
    x, y = np.meshgrid(np.arange(160), np.arange(112))
    background = np.where((x // 13 + y // 10) % 2 == 0, 12, 245)
    desk = np.where(x < 80, 40, 196)
    g = np.where(y < 32, background, np.where(y > 76, desk, 121)).astype("u1")
    cv.rectangle(g, (17, 32), (143, 76), 20, -1)
    centers = []
    for row in range(5):
        for col in range(17):
            u = int(29 + col * pitch + row % 2 * pitch * 0.5 * stagger)
            v = 41 + row * pitch
            cv.rectangle(g, (u - 2, v - 2), (u + 2, v + 2), 128, -1)
            centers.append((u, v))
    g = cv.GaussianBlur(g, (3, 3), 0.57)
    turn = cv.getRotationMatrix2D((80, 56), angle, 1)
    observed = cv.warpAffine(g, turn, g.shape[::-1])
    return observed, np.array(centers) @ turn[:, :2].T + turn[:, 2] + 0.5


class Keys(unittest.TestCase):
    def test_keys_map_to_distinct_centers(self):
        for pitch, angle in [(6, 0), (6, 15), (7, 5)]:
            g, centers = keyboard(pitch, angle)
            for image in (g, 255 - g):
                with self.subTest(pitch=pitch, angle=angle):
                    [(score, parts)] = propose(image)
                    role, casing = parts[0]
                    self.assertGreater(score, 0)
                    self.assertEqual(role, "keyboard")
                    self.assertGreaterEqual(len(parts[1:]), 8)
                    assigned = set()
                    for name, shape in parts[1:]:
                        self.assertEqual(name, "keycap")
                        self.assertGreater(cv.contourArea(shape.astype("f")), 0)
                        self.assertTrue(np.all(shape >= 0))
                        self.assertTrue(np.all(shape <= image.shape[::-1]))
                        point = shape.mean(0)
                        self.assertGreater(
                            cv.pointPolygonTest(
                                casing.astype("f"), tuple(map(float, point)), False
                            ),
                            0,
                        )
                        d = np.linalg.norm(centers - point, axis=1)
                        self.assertLess(d.min(), 0.2 * pitch)
                        assigned.add(int(d.argmin()))
                    self.assertEqual(len(assigned), len(parts) - 1)

    def test_unstaggered_grid(self):
        g, _ = keyboard(stagger=False)
        self.assertEqual(list(propose(g)), [])

    def test_one_axis_repetition(self):
        stripes = np.tile(np.arange(160) % 6 < 3, (112, 1)).astype("u1")
        for g in (stripes, stripes.T):
            self.assertEqual(list(propose(g * 180)), [])

    def test_featureless(self):
        for shape in [(112, 160), (160, 11)]:
            self.assertEqual(list(propose(np.full(shape, 70, "u1"))), [])
