"""Ablate a visor, its support and the inactive lenses independently."""

import unittest

import cv2 as cv
import numpy as np

from .signal_shape import propose
from .test_traffic_shape import signal


def side_view(count=3, pitch=18, *, spine=True, missing=None):
    image = np.full((144, 125), 205, "u1")
    height = count * pitch
    width = round(0.37 * height)
    x, y = 52, round(68 - height * 0.5)
    if spine:
        cv.rectangle(
            image, (x + round(0.48 * width), y), (x + width, y + height), 22, -1
        )
    for j in range(count):
        if j == missing:
            continue
        center = (x + round(0.325 * width), y + round(pitch * (j + 0.5)))
        cv.ellipse(
            image,
            center,
            (round(0.325 * width), round(0.35 * pitch)),
            0,
            0,
            360,
            24,
            -1,
        )
    return image


def aperture(*, lit=True, reflections=True, rim=True):
    image = np.full((140, 125), 115, "u1")
    cv.rectangle(image, (43, 24), (84, 116), 209, -1)
    cv.rectangle(image, (47, 29), (80, 111), 23, -1)
    for k, c in enumerate((42, 70, 98)):
        value = 235 if lit and k == 0 else 45 if reflections else 23
        cv.circle(image, (63, c), 8, value, -1)
    if not rim:
        image[24:117, 43:47] = 23
    return image


class SignalTest(unittest.TestCase):
    def test_count_and_orientation(self):
        for n in (3, 4, 5):
            for angle in (-12, 0, 10):
                matrix = cv.getRotationMatrix2D((62, 70), angle, 1)
                tilted = cv.warpAffine(
                    side_view(n), matrix, (125, 144), borderValue=205
                )
                for mirrored in (True, False):
                    image = cv.flip(tilted, 1) if mirrored else tilted
                    with self.subTest(count=n, angle=angle, mirror=mirrored):
                        ((score, parts),) = propose(image)
                        self.assertGreater(score, 0)
                        self.assertEqual(
                            [r for r, q in parts],
                            ["traffic_light"] + ["signal_visor"] * n,
                        )
                        centers = np.array([q.mean(0) for _, q in parts[1:]])
                        self.assertTrue(np.all(np.diff(centers[:, 1]) > 0))
                        np.testing.assert_allclose(
                            np.linalg.norm(np.diff(centers, axis=0), axis=1), 18, atol=3
                        )
                        self.assertEqual(
                            centers[:, 0].mean() > parts[0][1][:, 0].mean(), mirrored
                        )

    def test_air_gaps_and_continuous_back(self):
        solid = side_view()
        solid[41:96, 52:71] = 22
        for image in (
            solid,
            side_view(2),
            side_view(spine=False),
            side_view(missing=1),
        ):
            self.assertFalse(list(propose(image)))

    def test_separate_housings_do_not_suppress_each_other(self):
        image = side_view()
        parts = list(propose(np.hstack([image, cv.flip(image, 1)])))
        self.assertEqual(len(parts), 2)
        self.assertGreater(
            abs(parts[0][1][0][1][:, 0].mean() - parts[1][1][0][1][:, 0].mean()), 80
        )

    def test_bright_aperture_placement(self):
        for flip in (True, False):
            image = aperture()
            ((_, parts),) = propose(cv.flip(image, 0) if flip else image)
            self.assertEqual([r for r, q in parts], ["traffic_light", "signal_lens"])
            np.testing.assert_allclose(
                parts[1][1].mean(0), [63.5, 97.5 if flip else 42.5], atol=2
            )

    def test_requires_more_than_a_bright_spot(self):
        for image in (
            aperture(lit=False),
            aperture(reflections=False),
            aperture(rim=False),
            signal(shape="single"),
            signal(shape="square"),
            signal(shape="crossbar"),
        ):
            self.assertFalse(list(propose(image)))

    def test_existing_frontal_stack(self):
        ((_, parts),) = propose(signal())
        self.assertEqual(parts[0][0], "traffic_light")
        np.testing.assert_allclose(parts[0][1].mean(0), [56, 80], atol=4)
