"""Tests of shared fold geometry with and without a printed strip."""

import unittest

import cv2 as cv
import numpy as np

from .parcel_shape import propose


def carton(w=44, h=40, band=0.65, label=True, fold=True, taper=0.15):
    gray = np.full((120, 160), 65, "u1")
    x = 80 - w // 2
    y = 38
    top = np.array(
        [[x, y], [x + taper * w, y - 20], [x + w - taper * w, y - 20], [x + w, y]]
    ).astype("i")
    cv.fillConvexPoly(gray, top, 160 if fold else 225)
    cv.rectangle(gray, (x, y), (x + w, y + h), 225, -1)
    u = x + round(w * band)
    if label:
        cv.rectangle(gray, (u - 3, y + 4), (u + 3, y + h - 4), 248, -1)
        for v in range(y + 6, y + h - 4, 5):
            cv.rectangle(gray, (u - 1, v), (u + 1, v + 1), 60, -1)
    return cv.GaussianBlur(gray, (3, 3), 0.65)


class ParcelTest(unittest.TestCase):
    def test_faces_and_registration(self):
        for w, h in ((44, 40), (54, 40), (40, 54)):
            gray = carton(w, h)
            rows = list(propose(gray))
            self.assertEqual(len(rows), 1)
            score, parts = rows[0]
            self.assertTrue(0 < score <= 1)
            self.assertEqual(
                [name for name, _ in parts], ["parcel", "parcel_flap", "shipping_label"]
            )
            outline, flap, label = [q for _, q in parts]
            np.testing.assert_allclose(outline[:4], flap)
            np.testing.assert_allclose(
                label.mean(0), [80 + 0.15 * w, 38 + 0.5 * h], atol=2
            )
            for _, q in parts:
                self.assertTrue(np.all((q >= 0) & (q <= gray.shape[::-1])))
                self.assertLessEqual(len(q), 12)

    def test_move_printing_only(self):
        _, left = next(propose(carton(band=0.30)))
        _, right = next(propose(carton(band=0.65)))
        for j in (0, 1):
            np.testing.assert_allclose(left[j][1], right[j][1], atol=0.5)
        self.assertGreater(right[2][1][:, 0].mean() - left[2][1][:, 0].mean(), 12)

    def test_no_semantic_box_without_independent_marks(self):
        self.assertFalse(list(propose(carton(label=False))))

    def test_no_projection_without_fold_or_taper(self):
        self.assertFalse(list(propose(carton(fold=False))))
        self.assertFalse(list(propose(carton(taper=0))))
