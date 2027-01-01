"""Counterfactuals for finite rails and independent backrest supports."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import seatback_shape as ss
from .shape_search import insert_families


def fixture(w, kind="seat", n=6):
    g = np.full((124, 160), 180, np.uint8)
    x = 75
    y = 60
    a = y - 3 * w
    if kind == "bench":
        n = 14
    if kind != "no_rail":
        g[round(a - 1.3 * w) : a, int(x - 0.5 * n * w) : int(x + 0.5 * n * w)] = 65
    for j in range(n):
        cx = x + (j + 0.5 - n / 2) * w
        g[a:y, round(cx - 0.23 * w) : round(cx + 0.23 * w)] = 65
    g[y:] = 100
    if kind == "pattern":
        g[y::2] = 227
        g[y + 1 :: 2] = 30
    return cv.GaussianBlur(g, (3, 3), 0.49)


class SeatbackTests(unittest.TestCase):
    def test_multiple_scales_and_polarities(self):
        for w in (3, 6, 9, 10):
            frame = fixture(w)
            for rgb in (frame, 255 - frame, cv.flip(frame, 1)):
                with self.subTest(pitch=w):
                    found = ss.detect(rgb)
                    self.assertEqual(len(found), 1)
                    _, parts, rule, detail = found[0]
                    self.assertEqual(rule, ss.RULE)
                    self.assertEqual(detail["pitch"], w)
                    self.assertEqual(
                        [r for r, q in parts], ["chair"] + ["chair_slat"] * 6
                    )
                    for _, q in parts:
                        self.assertTrue(np.all((q >= 0) & (q <= 1)))
                        self.assertEqual(q.shape, (4, 2))
                    rows = insert_families([], np.array(rgb.shape[::-1]), found)
                    self.assertTrue(all(a.get("parent") == 0 for a, _, _ in rows[1:]))
                    self.assertEqual(len(rows), 7)

    def test_span_and_support(self):
        for w in (3, 6, 9, 10):
            for kind in ("bench", "no_rail", "pattern"):
                with self.subTest(pitch=w, control=kind):
                    self.assertEqual(ss.detect(fixture(w, kind)), [])

    def test_reject_a_continuous_sign_across_slots(self):
        # Supply identical crest and slot candidates. Change only the gap.
        g = np.full((120, 160), 160, np.uint8)
        size = np.array(g.shape[::-1])
        options = []
        for x in (30, 70, 110):
            q = list(ss.banquet._family((x, 50, 20), size))
            options.append((100.0, q))
            g[50:55, x - 10 : x + 11] = 40
        with patch.object(ss.banquet, "propose", return_value=options):
            self.assertEqual(len(list(ss.paired(g))), 3)
            g[50:55, 20:121] = 40
            self.assertFalse(list(ss.paired(g)))

    def test_reject_glints_on_bright_plane(self):
        g = np.full((120, 160), 60, np.uint8)
        size = np.array(g.shape[::-1])
        options = []
        for x in (40, 90):
            q = ss.block(x - 12, 40, x + 12, 60, size)
            options.append((100.0, [("chair", q)]))
            g[40:47, x - 12 : x + 13] = 180
        with patch.object(ss.banquet, "propose", return_value=options):
            self.assertEqual(len(list(ss.paired(g))), 2)
            g[62:] = 200
            self.assertFalse(list(ss.paired(g)))

    def test_paired_without_supplied_candidates(self):
        from .test_banquet_shape import padded, rail_group

        row = rail_group(4)
        for frame in (row, row[:, ::-1]):
            chairs = ss.detect(frame)
            self.assertEqual(len(chairs), 4)
            self.assertTrue(all(len(parts) == 4 for _, parts, _, _ in chairs))
        self.assertFalse(ss.detect(rail_group(2)))
        for w in (10, 12, 15, 18):
            self.assertEqual(len(ss.detect(padded(2, w))), 2)
        self.assertFalse(ss.detect(padded(2, table=False)))

    def test_empty_and_thin_inputs(self):
        for shape in ((14, 80), (24, 24), (160, 24), (160, 160)):
            self.assertEqual(ss.detect(np.zeros(shape, "u1")), [])
