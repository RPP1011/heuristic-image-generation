"""Challenge a cap row with controls keeping pitch, position and color fixed."""

import unittest

import cv2 as cv
import numpy as np

from . import neck_row_shape as nr


def row(pitch=12, rise=0, count=3, same=False, flare=True):
    image = np.full((118, 160, 3), 208, "u1")
    colors = [(155, 45, 25), (45, 125, 65), (60, 65, 152)]
    for j in range(count):
        x = 32 + j * pitch
        y = 18 + j * rise
        w = round(0.2 * pitch)
        h = round(0.3 * pitch)
        d = round(0.4 * pitch) if flare else w
        c = colors[j if not same else 0]

        def pt(t, delta, x=x, y=y):
            return round(x - 0.45 * t * rise) + delta, round(y + t * pitch)

        pts = [
            pt(t, k)
            for t, k in [
                (0, -w),
                (0.45, -w),
                (0.68, -d),
                (2.65, -d),
                (2.65, d),
                (0.68, d),
                (0.45, w),
                (0, w),
            ]
        ]
        cv.fillPoly(image, [np.array(pts)], c)
        cv.rectangle(image, (x - w, y), (x + w, y + h), (24, 40, 154), -1)
    return image


def offers(rgb):
    return nr.detect(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), rgb)


class TestNeckRow(unittest.TestCase):
    def test_pitch_and_sign(self):
        for pitch in [8, 12, 16, 20]:
            for rise in [-2, 0, 2]:
                for rgb in [row(pitch, rise), row(pitch, rise)[:, :, ::-1]]:
                    found = offers(rgb)
                    self.assertEqual(len(found), 3)
                    for _, parts, _, _ in found:
                        self.assertEqual(
                            [p[0] for p in parts], ["bottle", "bottle_cap"]
                        )
                        self.assertTrue(
                            all(np.all((q >= 0) & (q <= 1)) for _, q in parts)
                        )

    def test_no_invention(self):
        self.assertFalse(offers(row(count=2)))
        self.assertFalse(offers(row(same=True)))
        self.assertFalse(offers(row(flare=False)))
        self.assertFalse(nr.detect(np.zeros((80, 105), "u1")))

    def test_missing_base(self):
        image = row()
        image[49:] = image[48]
        self.assertFalse(offers(image))

    def test_mask_single_cap(self):
        image = row()
        image[15:24, 40:49] = 208
        self.assertFalse(offers(image))
