"""Remove independent cues or keep only one of two alternative bottle fits."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import bottle_row_shape as rows
from .test_bottle_shape import _scene


def _row(pitch=8, count=4, body=0.40, foot=True):
    g = np.full((96, 160), 185, "u1")
    for x in 35 + np.arange(count) * pitch:
        levels = pitch * np.array([0, 0.64, 1.04, 3.32, 3.40])
        if not foot:
            levels[-2:] = [78, 80]
        r = pitch * np.array([0.19, 0.19, body, body, body * 0.91])
        line = np.column_stack(
            [x + np.r_[-r, r[::-1]], 16 + np.r_[levels, levels[::-1]]]
        )
        cv.fillPoly(g, [np.rint(line * 16).astype("i4")], 40, shift=4)
    return g


class BottleRowTest(unittest.TestCase):
    def test_unlabeled_group_and_mirror(self):
        for pitch in (5, 7, 8, 12):
            gray = _row(pitch)
            centers = 35.5 + np.arange(4) * pitch
            for image, x in [(gray, centers), (gray[:, ::-1], 160 - centers[::-1])]:
                with self.subTest(pitch=pitch, first=x[0]):
                    found = list(rows.propose(image))
                    self.assertEqual(len(found), 4)
                    actual = []
                    for score, parts in found:
                        self.assertGreater(score, 0)
                        self.assertEqual(
                            [p[0] for p in parts], ["bottle", "bottle_neck"]
                        )
                        actual.append(parts[1][1][:, 0].mean())
                        self.assertAlmostEqual(
                            parts[0][1][:, 1].max(), 16 + 3.4 * pitch, delta=2
                        )
                    np.testing.assert_allclose(sorted(actual), x, atol=1)

    def test_require_repetition_shoulders_and_base(self):
        for gray in [
            _row(count=2),
            _row(body=0.19),
            _row(foot=False),
            _row().T,
            np.zeros((106, 160), "u1"),
        ]:
            self.assertFalse(list(rows.propose(gray)))

    def test_prefer_separate_label_when_both_claim_one_neck(self):
        gray = _row()
        fit, parts = next(rows.propose(gray))
        richer = parts + [("bottle_label", parts[0][1])]
        with patch.object(rows.bottle_shape, "propose", return_value=[(fit, richer)]):
            merged = list(rows.combined(gray))
        self.assertEqual(len(merged), 4)
        self.assertIs(merged[0][1], richer)

    def test_preserve_single_bottle(self):
        [(score, parts)] = rows.combined(_scene())
        self.assertGreater(score, 0)
        self.assertIn("bottle_label", [p[0] for p in parts])
