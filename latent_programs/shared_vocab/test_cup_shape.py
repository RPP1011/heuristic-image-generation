"""Controls for independently removing cup features in synthetic images."""

import unittest

import cv2 as cv
import numpy as np

from .cup_shape import propose


def drink(x=80, radius=25, foam=True, rim=True):
    gray = np.full((110, 160), 60, np.uint8)
    for scale, value in (
        (1.12, 235 if rim else 60),
        (1, 35),
        (0.57, 208 if foam else 35),
    ):
        cv.ellipse(
            gray,
            (x, 50),
            (round(radius * scale), round(radius * 0.88 * scale)),
            0,
            0,
            360,
            value,
            -1,
        )
    return gray


def mug(handle=True):
    gray = np.full((110, 160), 199, np.uint8)
    if handle:
        cv.ellipse(gray, (66, 49), (23, 21), 0, 0, 360, 20, 5)
    cv.fillPoly(
        gray, [np.array([[61, 17], [118, 17], [106, 84], [74, 84]], np.int32)], 20
    )
    return gray


class CupShapeTest(unittest.TestCase):
    def test_foam_scale_and_position(self):
        for x, r in ((47, 18), (95, 31)):
            with self.subTest(radius=r):
                ((score, parts),) = propose(drink(x, r))
                self.assertGreater(score, 0)
                self.assertEqual(
                    [role for role, *_ in parts], ["cup", "cup_rim", "cup_opening"]
                )
                self.assertAlmostEqual(parts[0][1][:, 0].mean(), x + 0.5, delta=1)
                self.assertEqual(parts[2][2], 1)
                lip, opening = parts[1][1], parts[2][1]
                self.assertGreater(np.ptp(lip[:, 1]), 1.5 * r)
                for point in opening:
                    self.assertGreater(
                        cv.pointPolygonTest(lip.astype("f"), tuple(point), True), 0
                    )
                for _, q, *_ in parts:
                    self.assertTrue(3 <= len(q) <= 12)
                    self.assertGreater(cv.contourArea(q.astype("f")), 1)

    def test_two_plain_openings(self):
        left = drink(34, 19, False)
        right = drink(115, 20, False)
        self.assertFalse(list(propose(left)))
        self.assertEqual(len(list(propose(np.maximum(left, right)))), 2)

    def test_plain_drink_requires_its_saucer_or_neighbor(self):
        y, x = np.indices((110, 160))
        distance = np.hypot(x - 80, y - 55)
        plain = np.where(distance <= 18, 104 - 2 * distance, 45).astype("u1")
        self.assertFalse(list(propose(plain)))
        plain[(distance > 18) & (distance < 33)] = 232
        ((_, parts),) = propose(plain)
        self.assertEqual(
            [role for role, *_ in parts], ["cup", "cup_rim", "cup_opening"]
        )
        self.assertLess(np.ptp(parts[0][1][:, 0]), 48)

    def test_handle_orientation(self):
        for gray, direction in ((mug(), -1), (cv.flip(mug(), 1), 1), (255 - mug(), -1)):
            ((_, parts),) = propose(gray)
            self.assertEqual([role for role, *_ in parts], ["cup", "cup_handle"])
            shell, handle = [q for _, q in parts]
            self.assertLess(direction * (shell[:, 0].mean() - handle[:, 0].mean()), 0)
            mask = np.zeros_like(gray)
            cv.fillPoly(mask, [np.rint(handle).astype("i4")], 1)
            self.assertEqual(mask[49, 53 if direction < 0 else 106], 0)

    def test_required_parts(self):
        for gray in (mug(False), drink(rim=False), np.zeros((120, 160), np.uint8)):
            self.assertFalse(list(propose(gray)))
