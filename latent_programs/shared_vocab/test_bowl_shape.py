"""Geometry controls for the small grayscale bowl detector."""

import unittest

import cv2 as cv
import numpy as np

from .bowl_shape import propose


def _scene(center=(80, 46), radius=35, shape="bowl"):
    image = np.full((130, 160), 220, np.uint8)
    x, y = center
    if shape == "cup":
        cv.rectangle(
            image, (x - radius, y), (x + radius, y + round(radius * 1.7)), 44, -1
        )
    elif shape != "disk":
        cv.ellipse(image, center, (radius, radius), 0, 0, 180, 44, -1)
    cv.ellipse(
        image,
        center,
        (radius, round(0.4 * radius)),
        0,
        0,
        360,
        44 if shape == "solid" else 125,
        -1,
    )
    return image


class BowlShapeTest(unittest.TestCase):
    def test_scale_and_polarity(self):
        for radius in (20, 35, 45):
            image = _scene(radius=radius)
            for frame in (image, 255 - image):
                with self.subTest(radius=radius, background=frame[0, 0]):
                    proposals = list(propose(frame))
                    self.assertEqual(len(proposals), 1)
                    score, parts = proposals[0]
                    self.assertGreater(score, 0)
                    self.assertEqual([role for role, _ in parts], ["bowl", "bowl_rim"])
                    shell, lip = [q for _, q in parts]
                    for poly in (shell, lip):
                        self.assertTrue(3 <= len(poly) <= 12)
                        self.assertTrue(
                            (poly >= 0).all() and (poly <= frame.shape[::-1]).all()
                        )
                    self.assertAlmostEqual(np.ptp(shell[:, 0]), 2 * radius, delta=4)
                    self.assertLess(
                        np.max(lip[:, 1]), np.max(shell[:, 1]) - radius * 0.25
                    )
                    self.assertGreater(np.max(lip[:, 1]), 46 + radius * 0.2)
                    self.assertLess(
                        cv.contourArea(lip.astype("f")),
                        0.15 * cv.contourArea(shell.astype("f")),
                    )

    def test_distinct_instances(self):
        pair = np.minimum(_scene((34, 37), 22), _scene((112, 72), 26))
        for frame in (pair, np.fliplr(pair)):
            self.assertEqual(len(list(propose(frame))), 2)

    def test_rim_and_base_required(self):
        for shape in ("disk", "solid", "cup"):
            with self.subTest(shape=shape):
                self.assertFalse(list(propose(_scene(shape=shape))))
        self.assertFalse(list(propose(np.zeros((107, 160), np.uint8))))

    def test_partial_occlusion_and_roll(self):
        frame = _scene()
        # Contents can interrupt the rear arc without hiding the near lip.
        cv.line(frame, (80, 40), (90, 12), 156, 15)
        for tilt in (-5, 0, 5):
            with self.subTest(tilt=tilt):
                tilted = cv.warpAffine(
                    frame,
                    cv.getRotationMatrix2D((80, 46), tilt, 1),
                    (160, 130),
                    borderValue=220,
                )
                self.assertEqual(len(list(propose(tilted))), 1)

    def test_unrelated_ellipse_above_base(self):
        frame = _scene(shape="solid")
        disk = _scene(shape="disk")
        for offset in (-18, 24):
            with self.subTest(offset=offset):
                shifted = frame.copy()
                shifted[np.roll(disk, offset, axis=1) == 125] = 125
                self.assertFalse(list(propose(shifted)))
