"""Check an oblique strip with independently editable controls."""

import unittest

import cv2 as cv
import numpy as np

from .cookware_shape import propose


def strip(n=4, dy=-3, edges=True, lower=True, extra=False, offset=0):
    y, x = np.indices((110, 160))
    line = 59 + dy * (x - 40) / 10
    image = np.full_like(x, 55, "u1")
    if edges:
        image[(y < line - 6) & (y > line - 10) & (x > 25) & (x < 110)] = 172
        image[
            (y > line + 8) & (y < line + (18 if lower else 200)) & (x > 25) & (x < 110)
        ] = 185
    for j in range(n):
        u = 40 + 10 * j
        v = 59 + dy * j + (offset if j == 1 else 0)
        cv.circle(image, (u, v), 1, 221, -1)
        if extra:
            cv.circle(image, (u, v + 4), 1, 221, -1)
    return cv.GaussianBlur(image, (3, 3), 0.6)


class ControlsTest(unittest.TestCase):
    def test_oblique_strip_and_knob_centers(self):
        image = strip()
        for frame in (image, 255 - image, image[:, ::-1]):
            rows = list(propose(frame))
            self.assertEqual(len(rows), 1)
            score, parts = rows[0]
            self.assertTrue(0 < score <= 1)
            self.assertEqual(
                [k for k, _ in parts], ["control_panel"] + ["stove_knob"] * 4
            )
            centers = np.array([p.mean(0) for _, p in parts[1:]])
            expected = np.array([[40.5 + 10 * j, 59.5 - 3 * j] for j in range(4)])
            if frame.strides[1] < 0:
                expected[:, 0] = 160 - expected[:, 0]
                expected = expected[::-1]
            np.testing.assert_allclose(centers, expected, atol=0.75)
            for _, poly in parts:
                self.assertLessEqual(len(poly), 12)
                self.assertTrue(np.all((poly >= 0) & (poly <= frame.shape[::-1])))

    def test_overlapping_runs_share_original_knobs(self):
        for dy in (0, -3, 3):
            rows = list(propose(strip(n=6, dy=dy)))
            self.assertEqual(len(rows), 1)
            _, parts = rows[0]
            self.assertEqual(len(parts), 7)
            np.testing.assert_allclose(
                [p[:, 0].mean() for _, p in parts[1:]],
                np.arange(40.5, 91, 10),
                atol=0.75,
            )

    def test_controls_without_structure_are_insufficient(self):
        self.assertFalse(list(propose(strip(edges=False))))
        self.assertFalse(list(propose(strip(lower=False))))
        self.assertFalse(list(propose(strip(extra=True))))

    def test_misalignment_and_missing_knob(self):
        self.assertFalse(list(propose(strip(n=3))))
        self.assertFalse(list(propose(strip(offset=3))))
