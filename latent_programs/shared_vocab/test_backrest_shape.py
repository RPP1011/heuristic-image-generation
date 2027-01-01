"""Independent slats, rail and occlusion controls for a single backrest."""

import unittest

import cv2 as cv
import numpy as np

from .backrest_shape import propose


def synthetic(width=8, slant=0.14, slope=0.15, bottom=-0.15, cap=True):
    y, x = np.mgrid[:110, :160]
    v = (y - 40.0) / width
    u = (x - 78.0) / width - slant * v
    rail = v - slope * u
    shape = ((abs(u) < 2.8) & (rail > -1) & (rail <= 0) & cap) | (
        (abs(u) < 2.76) & (abs((u % 1) - 0.5) < 0.21) & (rail > 0)
    )
    img = np.where(shape, 100, 225)
    img[v > 3.0 + bottom * u] = 176
    return cv.GaussianBlur(img.astype("u1"), (3, 3), 0.7)


class BackrestTest(unittest.TestCase):
    def test_single_rail_without_people_or_other_chairs(self):
        for pitch, lean in [(5, 0.18), (7, 0.22), (9, 0.22), (11, 0.24)]:
            frame = synthetic(pitch, lean)
            for values in (frame, 255 - frame):
                with self.subTest(pitch=pitch, lean=lean):
                    [(_, parts)] = propose(values)
                    self.assertEqual(parts[0][0], "chair")
                    self.assertGreaterEqual(len(parts), 4)
                    self.assertTrue(all(role == "chair_slat" for role, _ in parts[1:]))
                    for _, polygon in parts:
                        self.assertTrue(np.all(polygon >= 0))
                        self.assertTrue(np.all(polygon <= frame.shape[::-1]))
                        self.assertGreater(cv.contourArea(polygon.astype("f")), 0)

    def test_stripes_and_parallel_rails_are_ambiguous(self):
        for pitch, lean in [(5, 0.18), (7, 0.22), (9, 0.22), (11, 0.24)]:
            self.assertFalse(list(propose(synthetic(pitch, lean, cap=False))))
            self.assertFalse(list(propose(synthetic(pitch, lean, bottom=0.15))))

    def test_repeated_texture(self):
        frames = (
            np.full((107, 160), 100, "u1"),
            np.tile(np.array([10, 10, 200, 200], "u1"), (160, 40)),
        )
        for frame in frames:
            self.assertFalse(list(propose(frame)))
