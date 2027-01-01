"""Check console geometry using generated strips and outlines."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import console_shape as cs
from .shape_search import insert_families


def window():
    """Synthetic rectified window with a narrow adjacent bank of controls."""
    f = np.full((29, 47), 35.0, dtype="f")
    f[10:20, 5:29] = 91
    f[6:23, 31] = 174
    f[11:21:6, 34:41:2] = 115
    return f


class Console(unittest.TestCase):
    def test_control_strip_and_window(self):
        q = np.array([[20, 15], [80, 15], [80, 48], [20, 48]], "f")
        record = cs._appliance(q, window())
        self.assertIsNotNone(record)
        _, parts, _, _ = record
        self.assertEqual(
            [r for r, _ in parts], ["microwave", "microwave_window", "control_panel"]
        )
        self.assertLess(parts[1][1][:, 0].max(), parts[2][1][:, 0].min())
        for cut in (np.s_[6:23, 31], np.s_[7:23, 34:41], np.s_[10:20, 5:29]):
            trial = window()
            trial[cut] = 35
            self.assertIsNone(cs._appliance(q, trial))

    def test_hinge_and_projection(self):
        g = np.full((128, 160), 180, "u1")
        q = np.array([[94, 23], [128, 48], [116, 76], [82, 51]], "f")
        deck = np.array([[78, 52], [116, 80], [81, 97], [43, 69]], "i")
        cv.fillConvexPoly(g, deck, 17)
        cv.fillConvexPoly(g, q.astype("i"), 240)
        strength, lower, shift = cs._hinge(g, q)
        self.assertGreater(strength, 0.65)
        self.assertGreater(shift, 0.65)
        self.assertLess(lower[2, 0], q[2, 0])
        self.assertGreater(lower[2, 1], q[2, 1])
        blank = np.zeros_like(g)
        self.assertEqual(cs._hinge(blank, q)[0], 0)

    def test_insert_normalized_family_and_preserve_blank(self):
        g = np.full((100, 150), 128, "u1")
        self.assertEqual(cs.detect(g), [])
        self.assertEqual(cs.detect(g[:8]), [])
        q = np.array([[20, 15], [80, 15], [80, 48], [20, 48]], "f")
        with (
            patch.object(cs, "candidates", return_value=[(0, q)]),
            patch.object(cs, "_sample", return_value=window()),
        ):
            items = cs.detect(g)
        size = np.array(g.shape[::-1])
        rows = insert_families([], size, items, foreground=True)
        np.testing.assert_allclose(rows[0][1], q + 0.5)
        self.assertEqual([p.get("parent") for p, _, _ in rows], [None, 0, 0])
