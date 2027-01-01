"""Check independent support for glass walls, curved bases and repeated handles."""

import unittest

import cv2 as cv
import numpy as np

from . import tumbler_shape as ts


def mugs(h=16, count=3, shelf=True, loops=True):
    g = np.full((140, 200), 44, "u1")
    for x in range(50, 50 + count * 2 * h, 2 * h):
        cv.rectangle(
            g, (int(x - 1.3 * h), int(60 - 0.8 * h)), (x, int(60 + 0.8 * h)), 72, -1
        )
        if loops:
            cv.ellipse(
                g, (x, 60), (round(0.43 * h), round(0.54 * h)), 0, -90, 90, 172, 2
            )
    if shelf:
        cv.rectangle(g, (10, int(60 + 0.8 * h)), (180, int(60 + 1.20 * h)), 170, -1)
    return cv.GaussianBlur(g, (3, 3), 0.66)


def glass(w=22, curved=True):
    g = np.full((110, 160), 180, "u1")
    x, y = 55, 60
    for l in [x, x + w]:
        cv.line(g, (l, y - int(w * 0.42)), (l, y + int(w * 0.5)), 103, 2)
    cv.rectangle(g, (x, y), (x + w, y + int(w * 0.65)), 68, -1)
    if curved:
        cv.ellipse(
            g,
            (x + w // 2, y + int(w * 0.65)),
            (w // 2, int(w * 0.25)),
            0,
            0,
            180,
            68,
            -1,
        )
    return cv.GaussianBlur(g, (3, 3), 0.6)


class TumblerTests(unittest.TestCase):
    def test_empty_and_small_images(self):
        for shape in [(6, 6), (32, 160), (123, 267), (160, 160)]:
            self.assertEqual(ts.detect(np.zeros(shape, "u1")), [])

    def test_mugs_need_repeated_arch_and_shelf(self):
        for image in (mugs(count=2), mugs(shelf=False), mugs(loops=False)):
            self.assertFalse(ts.repeated(image))
        rows = ts.repeated(mugs())
        self.assertEqual(len(rows), 3)
        for _, family, rule, details in rows:
            self.assertEqual([role for role, q in family], ["cup", "cup_handle"])
            self.assertEqual(rule, ts.RULE)
            self.assertGreater(details["pitch"], 0)
            for _, q in family:
                self.assertTrue(np.all((q >= 0) & (q <= 1)))
                self.assertLessEqual(len(q), 12)

    def test_round_foot_must_have_walls_above_fill(self):
        g = glass()
        self.assertEqual(len(ts.detect(g)), 1)
        no_wall = g.copy()
        no_wall[:60] = 180
        self.assertEqual(ts.detect(no_wall), [])
        self.assertEqual(ts.detect(glass(curved=False)), [])

    def test_symmetric_grille_and_split_fill(self):
        grille = mugs()
        for x in [50, 82, 114]:
            cv.ellipse(grille, (x + 3, 60), (5, 8), 0, 0, 360, 175, 2)
        self.assertEqual(ts.detect(grille), [])
        split = glass()
        split[60:73, 65:75] = 23
        self.assertEqual(ts.detect(split), [])
