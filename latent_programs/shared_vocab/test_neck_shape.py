"""Independent silhouettes and placement perturbations for bottle pairs."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import neck_shape as ns


def draw(
    centers=(50, 73), w=20, top=12, second=0, label=True, leg=True, foot=0, narrow=True
):
    g = np.full((120, 160), 182, "u1")
    for k, x in enumerate(centers):
        y = top + (second if k else 0)
        xs = (
            np.array([-0.20, -0.20, -0.5, -0.5, -0.4, 0.4, 0.5, 0.5, 0.20, 0.20])
            if narrow
            else np.array([-0.5] * 5 + [0.5] * 5)
        )
        ys = np.array([0, 0.8, 1.2, 3.4, 3.5, 3.5, 3.4, 1.2, 0.8, 0])
        if not leg:
            ys[3:7] = 5.5
        if k:
            ys[3:7] += foot
        pts = np.stack([x + w * xs, y + w * ys], 1)
        cv.fillPoly(g, [np.rint(pts).astype("i4")], 27)
        if label:
            cv.rectangle(
                g,
                (x - round(w * 0.37), y + round(w * 1.65)),
                (x + round(w * 0.37), y + round(w * 2.7)),
                217,
                -1,
            )
    return g


class NeckShapeTest(unittest.TestCase):
    def test_necks_follow_each_measured_center(self):
        for centers, width in [((50, 73, 96), 20), ((20, 37), 14)]:
            g = draw(centers=centers, w=width)
            out = list(ns.propose(g))
            xs = sorted(parts[1][1][:, 0].mean() for _, parts in out)
            np.testing.assert_allclose(xs, np.array(centers) + 0.5, atol=1)
            for _, parts in out:
                self.assertEqual(
                    [p[0] for p in parts], ["bottle", "bottle_neck", "bottle_label"]
                )
                shell, neck, band = [p[1] for p in parts]
                self.assertLess(np.ptp(neck[:, 0]), np.ptp(shell[:, 0]))
                self.assertLess(neck[:, 1].max(), band[:, 1].min())
                self.assertTrue((shell >= 0).all() and (shell <= g.shape[::-1]).all())

    def test_broken_print_preserves_shoulders(self):
        g = draw()
        # Break the solid panel into short rows without erasing its outline.
        g[45:66:3, 42:82] = np.minimum(28, g[45:66:3, 42:82])
        out = list(ns.propose(g))
        self.assertEqual(len(out), 2)
        for _, parts in out:
            self.assertEqual([p[0] for p in parts], ["bottle", "bottle_neck"])

    def test_missing_partner_or_mismatched_extents(self):
        for g in [draw(centers=(50,)), draw(second=13), draw(foot=1), draw(leg=False)]:
            self.assertFalse(list(ns.propose(g)))

    def test_repeated_rectangles_and_unmarked_stems(self):
        for g in (draw(label=False), draw(narrow=False), np.full((120, 160), 60, "u1")):
            self.assertFalse(list(ns.propose(g)))

    def test_earlier_fit_preserved_without_duplicate(self):
        g = draw()
        prior = next(ns.propose(g))
        with patch.object(ns.bottle_row_shape, "combined", return_value=[prior]):
            actual = list(ns.combined(g))
        self.assertEqual(len(actual), 2)
        self.assertIs(actual[0][1], prior[1])
