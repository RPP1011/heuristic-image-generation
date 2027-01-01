"""Check separate door motion, stacked opening evidence and panel binding."""

import unittest
from unittest.mock import patch

import numpy as np

from . import range_shape as rs
from .test_cookware_shape import strip


class TestRangeShape(unittest.TestCase):
    def test_attach_only_supported_panel(self):
        for img in (strip(), strip()[:, ::-1]):
            self.assertFalse(list(rs.panels(img)))
            [(score, parts)] = list(rs.ovens(img))
            self.assertGreater(score, 0)
            self.assertEqual(
                [p[0] for p in parts],
                ["oven", "oven_door", "control_panel"] + ["stove_knob"] * 4,
            )
            self.assertEqual([p[2] for p in parts[3:]], [2] * 4)

    def test_unenclosed_panel_remains_separate(self):
        img = strip(lower=False)
        controls = list(rs.cookware_shape.propose(strip()))
        with patch.object(rs.cookware_shape, "propose", return_value=controls):
            self.assertFalse(list(rs.ovens(img)))
            self.assertEqual(len(list(rs.panels(img))), 1)

    def test_parallel_lines_without_structure_are_insufficient(self):
        col = np.full((100, 22), 160.0)
        col[40:50] = col[60:70] = 30.0
        self.assertIsNone(rs._double(col, 0, 40, 22, 10, col))
        col[30:40, ::2] = col[50:60, ::2] = 70
        col[30:40:2] = col[50:60:2] = 180
        self.assertIsNotNone(rs._double(col, 0, 40, 22, 10, col))
        col[60:70] = 165.0
        self.assertIsNone(rs._double(col, 0, 40, 22, 10, col))

    def test_each_window_belongs_to_a_distinct_door(self):
        img = np.full((110, 160), 150, "u1")
        with (
            patch.object(rs, "_panes", return_value=[(36, 40, 26, 10, img[:, 38:60])]),
            patch.object(rs, "_double", return_value=60),
        ):
            [(_, parts)] = list(rs._stack(img))
            self.assertEqual(
                [p[0] for p in parts],
                ["oven", "oven_door", "oven_window", "oven_door", "oven_window"],
            )
            self.assertEqual([parts[2][2], parts[4][2]], [1, 3])

    def test_three_aligned_pieces(self):
        bands = [(30, 54, 30, 7, 30, 0.92), (28, 24, 33, 18, 125, 0.90)]
        self.assertTrue(rs._triple(26, 67, 31, bands))
        self.assertFalse(rs._triple(26, 67, 31, bands[:1]))
        self.assertFalse(rs._triple(75, 67, 31, bands))

    def test_keep_existing_oven(self):
        img = np.zeros((110, 160), "u1")
        p = np.array([[40, 50], [65, 50], [65, 85], [40, 85]], float)
        with (
            patch.object(rs.oven_shape, "propose", return_value=[(0.7, [("oven", p)])]),
            patch.object(rs, "propose", return_value=[(0.9, [("oven", p + 1)])]),
        ):
            [(score, _)] = list(rs.ovens(img))
            self.assertEqual(score, 0.7)
