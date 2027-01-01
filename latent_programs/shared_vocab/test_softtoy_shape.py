"""Controls for toy faces with hidden ears."""

import unittest

import cv2 as cv
import numpy as np

from .softtoy_shape import detect
from .test_plush_shape import _scene


class SoftToyTest(unittest.TestCase):
    def test_obscured_ears(self):
        for d in (15, 18, 20, 24):
            gray = _scene(d, ears=())
            with self.subTest(d=d):
                [(_, parts, _, _)] = detect(gray)
                self.assertEqual(
                    [role for role, _ in parts],
                    ["teddy_bear", "bear_head", "eye", "eye", "nose"],
                )
                for _, q in parts:
                    self.assertTrue(((q >= 0) & (q <= 1)).all())
                    self.assertLessEqual(len(q), 12)

    def test_reject_incomplete_marks(self):
        for option in ({"eyes": (-1,)}, {"nose": False}, {"eyes": ()}):
            self.assertFalse(detect(_scene(ears=(), **option)))

    def test_reject_marks_without_head(self):
        gray = np.full((150, 160), 210, dtype="u1")
        for x in (70, 90):
            cv.circle(gray, (x, 47), 2, 35, -1)
        cv.ellipse(gray, (80, 57), (5, 4), 0, 0, 360, 35, -1)
        self.assertFalse(detect(cv.GaussianBlur(gray, (3, 3), 0.7)))
