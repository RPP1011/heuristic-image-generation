"""Controls for repeated rings in perspective."""

import unittest

import cv2 as cv
import numpy as np

from . import pastry_shape as ps


class PastryTest(unittest.TestCase):
    def test_depth_pair_and_outer_edge(self):
        a = np.array(
            [
                [40, 55, 8, 4, 0.8, 0.15, 0.96, 14, 0.9, 0.3, 0.65],
                [57, 54, 10, 4, 0.7, 0.18, 0.92, 14, 0.91, 0.6, 0.6],
            ],
            float,
        )
        self.assertEqual(2, len(ps._cluster(a)))
        self.assertFalse(ps._cluster(a[:1]))
        a[1, 10] = 0.2
        self.assertFalse(ps._cluster(a))
        a[1, 10] = 0.65
        a[0, 9] = 0.6
        self.assertFalse(ps._cluster(a))

    def test_baked_rings(self):
        rgb = np.full((112, 160, 3), 20, np.uint8)
        for x in [18, 44, 70, 96, 122, 148]:
            cv.ellipse(rgb, (x, 60), (12, 10), 0, 0, 360, (168, 112, 56), -1)
            cv.ellipse(rgb, (x, 60), (4, 4), 0, 0, 360, (11, 9, 5), -1)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        results = ps.detect(gray, rgb)
        self.assertEqual(len(results), 6)
        for _, [(role, q)], _, meta in results:
            self.assertEqual(role, "donut")
            self.assertEqual(q.shape, (12, 2))
            self.assertTrue(((q >= 0) & (q <= 1)).all())
            self.assertEqual(meta["group_size"], 6)
        self.assertFalse(ps.detect(gray, None))
        self.assertFalse(ps.detect(gray, cv.cvtColor(gray, cv.COLOR_GRAY2RGB)))
