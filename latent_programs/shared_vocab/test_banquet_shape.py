"""Geometric controls independent of COCO and of the production outline."""

import unittest

import cv2 as cv
import numpy as np

from . import banquet_shape as bs


def rail_group(count):
    gray = np.full((110, 160), 200, "u1")
    for i in range(count):
        x = 24 + 29 * i
        y = 39 + i
        cv.rectangle(gray, (x - 8, y), (x + 8, y + 4), 55, -1)
        cv.rectangle(gray, (x - 2, y), (x + 2, y + 16), 55, -1)
        cv.rectangle(gray, (x - 7, y + 15), (x + 7, y + 18), 55, -1)
        for side in (1, -1):
            cv.line(gray, (x + 8 * side, y + 2), (x + 6 * side, y + 26), 55, 1)
    return cv.GaussianBlur(gray, (3, 3), 0.62)


def padded(count, width=12, table=True):
    g = np.full((100, 160), 44, "u1")
    for i in range(count):
        x, y = 31 + int(2.1 * width * i), 30 + i
        cv.rectangle(g, (x - width // 2, y), (x + width // 2, y + width), 27, -1)
        cv.rectangle(
            g, (x - width // 2, y), (x + width // 2, y + int(0.22 * width)), 210, -1
        )
        cv.ellipse(g, (x, y + int(0.78 * width)), (width // 3, 2), 0, 0, 360, 169, -1)
    if not table:
        g[30 + width + 2 :: 2] = 229
    return cv.GaussianBlur(g, (3, 3), 0.6)


class BanquetTest(unittest.TestCase):
    def test_quiet_backgrounds(self):
        for shape in [(5, 5), (100, 160), (150, 86)]:
            self.assertEqual([], list(bs.propose(np.full(shape, 90, "u1"))))

    def test_neighbors(self):
        self.assertEqual([], list(bs.propose(rail_group(2))))
        gray = rail_group(4)
        families = list(bs.propose(gray))
        self.assertEqual(len(families), 4)
        for _, parts in families:
            self.assertEqual(
                [r for r, q in parts], ["chair", "chair_leg", "chair_leg", "seat"]
            )
            self.assertTrue(all(((q >= 0) & (q <= 1)).all() for r, q in parts))
        self.assertEqual(len(list(bs.propose(gray[:, ::-1]))), 4)

    def test_no_support(self):
        gray = rail_group(3)
        gray[58:] = 200
        self.assertEqual([], list(bs.propose(gray)))

    def test_crest_and_plane(self):
        self.assertEqual([], list(bs.propose(padded(1))))
        self.assertEqual([], list(bs.propose(padded(2, table=False))))
        for width in (10, 12, 15, 18):
            parts = list(bs.propose(padded(2, width)))
            self.assertEqual(
                [[role for role, q in family] for _, family in parts],
                [["chair"], ["chair"]],
            )
