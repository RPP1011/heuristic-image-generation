"""Geometry and rejection tests for the spoon detector."""

import unittest

import cv2 as cv
import numpy as np

from .ladle_shape import detect, search, supported


def silhouette(head, handle, angle=0, short=False):
    a = np.full((160, 160), 30, dtype=np.uint8)
    if head:
        cv.ellipse(a, (58, 80), (16, 10), 0, 0, 360, 230, -1)
    if handle:
        cv.rectangle(a, (58, 78), (108 if short else 138, 82), 230, -1)
    return cv.warpAffine(
        a,
        cv.getRotationMatrix2D((80, 80), angle, 1.0),
        (160, 160),
        borderMode=cv.BORDER_REPLICATE,
    )


class SpoonTest(unittest.TestCase):
    def test_head_and_handle(self):
        for angle in (0, 30, 55, 90, 132, 180):
            with self.subTest(angle=angle):
                image = silhouette(True, True, angle)
                found = detect(image)
                self.assertEqual(len(found), 1)
                _, family, _, _ = found[0]
                role, poly = family[0]
                self.assertEqual(role, "spoon")
                self.assertLessEqual(len(poly), 12)
                self.assertTrue(((poly >= 0) & (poly <= 1)).all())
                mask = (
                    cv.fillPoly(
                        np.zeros_like(image),
                        [np.rint(poly * 160 - 0.5).astype("i4")],
                        1,
                    )
                    > 0
                )
                truth = image > 130
                self.assertGreater((truth & mask).sum() / (truth | mask).sum(), 0.6)

    def test_short_handle(self):
        image = 255 - silhouette(True, True, short=True)
        self.assertEqual(len(detect(image, cv.cvtColor(image, cv.COLOR_GRAY2RGB))), 1)

    def test_neither_part_alone(self):
        for a in ((False, False), (True, False), (False, True)):
            self.assertFalse(detect(silhouette(*a)))
        disconnected = silhouette(True, True)
        disconnected[:, 77:81] = 30
        self.assertFalse(detect(disconnected))

    def test_flat_head(self):
        image = silhouette(False, True)
        cv.rectangle(image, (40, 70), (73, 90), 230, -1)
        self.assertFalse(detect(image))

    def test_endpoints_and_shaft_profile(self):
        image = silhouette(True, True)
        axis, widths, centers, short, _ = next(
            r for r in search(image, None) if supported(image, *r[:4])
        )
        self.assertFalse(supported(np.zeros_like(image), axis, widths, centers, short))
        pointed = widths.copy()
        pointed[-1] = 0
        self.assertFalse(supported(image, axis, pointed, centers, short))
        wavy = widths.copy()
        wavy[-2] += 1
        self.assertFalse(supported(image, axis, wavy, centers, short))
