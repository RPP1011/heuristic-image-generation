"""Scale and omission controls for four-tine fork detection."""

import unittest

import cv2 as cv
import numpy as np

from .utensil_shape import propose


def fork(pitch=5, angle=0, handle=True, count=4):
    gray = np.full((150, 160), 200, "u1")
    end = 15 + 6 * pitch
    if handle:
        cv.line(gray, (75, end), (75, end + 17 * pitch), 38, pitch - 1)
        neck = np.array(
            [[-2, 0], [2, 0], [2, 1], [0.4, 3], [-0.4, 3], [-2, 1]]
        ) * pitch + [75, end]
        cv.fillConvexPoly(gray, neck.astype("i4"), 38)
    for j in range(count):
        x = int(75 + pitch * (j - 1.5))
        cv.line(gray, (x, 15), (x, end), 38, max(1, pitch // 3))
    turn = cv.getRotationMatrix2D((80, 75), angle, 1)
    gray = cv.warpAffine(gray, turn, gray.shape[::-1], borderValue=200)
    return cv.GaussianBlur(gray, (3, 3), 0.52)


class UtensilShape(unittest.TestCase):
    def test_turn_and_scale(self):
        for pitch, angle in [(4, 10), (5, 0), (5, 30)]:
            with self.subTest(pitch=pitch, angle=angle):
                g = fork(pitch, angle)
                [(score, parts)] = propose(g)
                self.assertGreater(score, 0)
                self.assertEqual(
                    [role for role, _ in parts],
                    ["fork"] + 4 * ["fork_tine"] + ["utensil_handle"],
                )
                for _, poly in parts:
                    self.assertGreater(cv.contourArea(poly.astype("f")), 0)
                    self.assertTrue(np.all(poly >= 0))
                    self.assertTrue(np.all(poly <= g.shape[1::-1]))

    def test_rack_or_missing_tine(self):
        for count in [3, 6]:
            self.assertFalse(list(propose(fork(count=count))))

    def test_missing_neck(self):
        for angle in [0, 30]:
            self.assertFalse(list(propose(fork(angle=angle, handle=False))))

    def test_featureless_input(self):
        for shape in [(120, 160), (160, 12)]:
            self.assertFalse(list(propose(np.full(shape, 150, "u1"))))
