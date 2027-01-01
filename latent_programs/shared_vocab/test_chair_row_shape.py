"""Positive and ablation controls using only constructed geometry."""

import unittest

import cv2 as cv
import numpy as np

from .chair_row_shape import propose


def row(width=18, count=3, slats=True, legs=True, rail=True, shift=0):
    g = np.full((128, 160), 200, "u1")
    for i in range(count):
        x = 28 + round(1.34 * width * i)
        y = 42 + shift * i
        half = width // 2
        arch = round(0.42 * width)
        seat = y + width
        if rail:
            cv.ellipse(g, (x, y + arch), (half, arch), 0, 180, 360, 40, 1, cv.LINE_AA)
            for side in [-1, 1]:
                cv.line(
                    g, (x + side * half, y + arch), (x + side * (half - 1), seat), 40, 1
                )
        if slats:
            for k in range(-half + 2, half, 2):
                cv.line(g, (x + k, y + arch), (x + k, seat - 1), 65, 1)
        cv.line(g, (x - half + 1, seat), (x + half - 1, seat), 30, 1)
        if legs:
            for s in [-1, 1]:
                cv.line(
                    g,
                    (x + s * round(0.22 * width), seat),
                    (x + s * round(0.4 * width), seat + width),
                    40,
                    1,
                    cv.LINE_AA,
                )
    return g


class RowTest(unittest.TestCase):
    def test_scales_and_polarity(self):
        for width in (14, 18, 22, 34):
            g = row(width, shift=1)
            for img in (g, 255 - g, cv.flip(g, 1)):
                with self.subTest(width=width):
                    result = list(propose(img))
                    self.assertEqual(len(result), 3)
                    for _, parts in result:
                        self.assertEqual(
                            [role for role, _ in parts],
                            ["chair", "chair_back", "seat", "chair_leg", "chair_leg"],
                        )
                        self.assertLess(
                            parts[-2][1][:, 0].mean(), parts[-1][1][:, 0].mean()
                        )
                        for _, polygon in parts:
                            self.assertTrue(
                                np.all((polygon >= 0) & (polygon < img.shape[::-1]))
                            )

    def test_partial_support_is_not_a_row(self):
        for option in ("legs", "rail", "slats"):
            with self.subTest(missing=option):
                self.assertFalse(list(propose(row(**{option: False}))))
        self.assertFalse(list(propose(row(count=2))))

    def test_overlapping_triples_do_not_invent_or_repeat_chairs(self):
        g = row(count=5, shift=-1)
        whole = list(propose(g))
        self.assertEqual(len(whole), 5)
        # Remove one chair's legs. Only the three intact neighbors on
        # the right are still a supported row.
        g[:, 42:62] = row(count=5, shift=-1, legs=False)[:, 42:62]
        remaining = list(propose(g))
        self.assertEqual(len(remaining), 3)
        self.assertTrue(all(parts[0][1][:, 0].min() > 62 for _, parts in remaining))
