"""Controlled small pairs, occlusions and repeated non-bottles."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import shelf_shape


def draw(
    x=44, y=19, pitch=10, label=True, neck=True, drop=0, similar=False, alone=False
):
    g = np.full((120, 160), 156, "u1")
    for j, c in enumerate((x, x + pitch)):
        if j and alone:
            continue
        r = max(1, round(pitch * 0.13))
        d = round(pitch * 0.33)
        h = round(2.55 * pitch)
        t = y + round(0.52 * pitch)
        bottom = y + h + (drop if j else 0)
        neck_radius = r if neck else d
        cv.rectangle(g, (c - neck_radius, y), (c + neck_radius, t), 30, -1)
        cv.rectangle(g, (c - d, t), (c + d, bottom), 30, -1)
        if label and (j or similar):
            cv.rectangle(
                g,
                (c - d + 1, t + round(0.53 * pitch)),
                (c + d - 1, bottom - 3),
                145,
                -1,
            )
    return g


class ShelfShapeTest(unittest.TestCase):
    def test_small_pairs_and_reflections(self):
        for x, y, pitch in [(37, 15, 7), (61, 22, 10), (107, 45, 14)]:
            g = draw(x, y, pitch)
            for img, flipped in (
                (g, False),
                (cv.GaussianBlur(g, (3, 3), 0.65), False),
                (g[:, ::-1].copy(), True),
            ):
                with self.subTest(x=x, flipped=flipped):
                    found = list(shelf_shape.propose(img))
                    self.assertEqual(len(found), 2)
                    centers = []
                    for score, fam in found:
                        self.assertTrue(0 < score <= 1)
                        self.assertEqual([r for r, _ in fam], ["bottle", "bottle_neck"])
                        shell, neck = [p for _, p in fam]
                        self.assertLess(np.ptp(neck[:, 0]), np.ptp(shell[:, 0]))
                        self.assertAlmostEqual(shell[:, 1].min(), y, delta=1.5)
                        self.assertAlmostEqual(
                            shell[:, 1].max(), y + round(2.55 * pitch) + 1, delta=2.5
                        )
                        centers.append(neck[:, 0].mean())
                    target = np.array([x + 0.5, x + pitch + 0.5])
                    if flipped:
                        target = img.shape[1] - target
                    np.testing.assert_allclose(
                        sorted(centers), sorted(target), atol=0.75
                    )

    def test_unverified_pair_abstains(self):
        for options in (
            {"label": False},
            {"similar": True},
            {"neck": False},
            {"alone": True},
            {"drop": 10},
        ):
            with self.subTest(options=options):
                self.assertFalse(list(shelf_shape.propose(draw(**options))))

    def test_earlier_detection_retains_ownership(self):
        img = draw()
        prior = next(shelf_shape.propose(img))
        with patch.object(shelf_shape.neck_shape, "combined", return_value=[prior]):
            remaining = list(shelf_shape.propose(img))
        self.assertEqual(len(remaining), 1)
        self.assertGreater(
            abs(remaining[0][1][1][1][:, 0].mean() - prior[1][1][1][:, 0].mean()), 8
        )
