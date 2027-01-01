"""Isolate the shape evidence needed to bind a pair of wheels."""

import unittest

import cv2 as cv
import numpy as np

from .cycle_shape import propose


def scene(radius=16, frame=True, hubs=True, body=False, inner=True):
    image = np.full((120, 160), 196, "u1")

    def point(x, y):
        return round(80 + (x - 1.5) * radius), round(78 - y * radius)

    for x in (0, 3):
        cv.circle(image, point(x, 0), radius, 29, 2, cv.LINE_AA)
        if hubs:
            cv.circle(image, point(x, 0), 2, 29, -1, cv.LINE_AA)
    if frame:
        for x, top in [(0, 0.75), (3, 2.45)]:
            cv.line(image, point(x, 0), point(top, 1.8), 21, 2, cv.LINE_AA)
        if inner:
            cv.line(image, point(1.3, -0.1), point(0.75, 1.8), 21, 2, cv.LINE_AA)
            cv.line(image, point(0, 0), point(1.3, -0.1), 21, 2, cv.LINE_AA)
            cv.line(image, point(1.3, -0.1), point(2.55, 1.35), 21, 2, cv.LINE_AA)
            cv.line(image, point(0.91, 1.35), point(2.55, 1.35), 21, 2, cv.LINE_AA)
    if body:
        cv.rectangle(image, point(-1.3, 1.8), point(4.3, 0.75), 64, -1)
    return cv.GaussianBlur(image, (3, 3), 0.65)


class CycleShapeTest(unittest.TestCase):
    def test_two_attached_wheels(self):
        for radius in (12, 16, 22):
            original = scene(radius)
            for image in (original, cv.flip(original, 1)):
                with self.subTest(radius=radius):
                    [(score, parts)] = propose(image)
                    self.assertGreater(score, 0.6)
                    self.assertLessEqual(score, 1)
                    self.assertEqual(
                        [role for role, _ in parts], ["bicycle", "wheel", "wheel"]
                    )
                    for index, (_, q) in enumerate(parts[1:]):
                        expected = [80 + radius * (index - 0.5) * 3, 78]
                        np.testing.assert_allclose(q.mean(0), expected, atol=1.8)
                        np.testing.assert_allclose(
                            np.ptp(q, axis=0), 2 * radius, atol=3
                        )
                    for _, q in parts:
                        self.assertTrue(3 <= len(q) <= 12)
                        self.assertTrue(
                            (q >= 0).all() and (q <= image.shape[::-1]).all()
                        )

    def test_isolated_rims_and_vehicle_body(self):
        for image in (
            scene(frame=False),
            scene(frame=False, hubs=False),
            scene(frame=False, body=True),
            scene(inner=False),
            np.zeros((120, 160), "u1"),
        ):
            self.assertFalse(list(propose(image)))

    def test_no_partner(self):
        image = scene()
        image[:, 97:] = 196
        self.assertFalse(list(propose(image)))
