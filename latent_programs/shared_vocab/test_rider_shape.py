"""Controls for combining a contact arc with the steering and frame evidence."""

import unittest

import cv2 as cv
import numpy as np

from .rider_shape import detect


def fixture(shaft=True, engine=True):
    g = np.full((120, 160), 172, "u1")
    if engine:
        cv.rectangle(g, (48, 42), (124, 76), 20, -1)
        for x in range(62, 122, 6):
            for y in range(44, 73, 9):
                cv.rectangle(g, (x, y), (x + 2, y + 5), 134, -1)
    cv.circle(g, (48, 80), 15, 17, -1)
    cv.circle(g, (48, 80), 11, 130, -1)
    cv.circle(g, (48, 80), 6, 43, -1)
    if shaft:
        cv.line(g, (48, 80), (57, 43), 26, 7)
        cv.line(g, (48, 80), (57, 43), 223, 2)
    return g


class TestRiderShape(unittest.TestCase):
    def test_assembly(self):
        gray = fixture()
        for image, x in [(gray, 48), (gray[:, ::-1], 111)]:
            [(score, parts, _, details)] = detect(image)
            self.assertTrue(0 < score <= 1)
            self.assertGreater(details["span"], 1)
            self.assertEqual([name for name, q in parts], ["motorcycle", "wheel"])
            for _, points in parts:
                self.assertLessEqual(len(points), 12)
                self.assertTrue(np.all((points >= 0) & (points <= 1)))
            wheel = parts[1][1]
            np.testing.assert_allclose(
                wheel.mean(0) * image.shape[::-1], [x, 80], atol=2
            )

    def test_incomplete(self):
        for shaft, engine in [(True, False), (False, True), (False, False)]:
            self.assertFalse(detect(fixture(shaft, engine)))
        self.assertFalse(detect(np.zeros((80, 120), "u1")))
