"""Checks for the independent evidence needed to claim a dining plane."""

import unittest

import numpy as np

from .scene_checks import extend
from .utensils_shape import _rims, _select, detect


class DiningSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((100, 160), 145, "u1")
        self.rgb = np.repeat(self.gray[..., None], 3, axis=2)
        self.bands = np.array([-2] * 4 + [2] * 6, float)
        self.rows = np.zeros((2, 20))
        self.rows[:, 0] = [41, 115]
        self.rows[:, 1] = 68
        self.rows[:, 2] = 17
        self.rows[:, 3] = 0.65
        self.rows[:, 14] = 0.6
        self.rows[:, 18] = 0.95

    def select(self, votes=(2.35, 0.0, 0.75)):
        return _select(self.gray, self.rgb, votes, self.bands, self.rows)

    def test_plane_behind_claims(self):
        items = self.select()
        role, outline = items[0][1][0]
        self.assertEqual(role, "dining_table")
        self.assertEqual(outline.shape, (10, 2))
        self.assertTrue(((outline >= 0) & (outline <= 1)).all())
        poly = np.array([[60, 50], [100, 50], [100, 80], [60, 80]])
        rows = [
            ({"role": "person"}, poly, {}),
            ({"role": "head", "parent": 0}, poly, {}),
        ]
        after = extend(rows, np.array([160, 100]), items, foreground=False)
        self.assertEqual(after[0][0]["role"], "dining_table")
        self.assertEqual(after[2][0]["parent"], 1)
        self.assertEqual(rows[1][0]["parent"], 0)

    def test_conflicts(self):
        self.assertFalse(detect(self.gray, self.rgb))
        self.assertFalse(self.select((2.35, 1.1, 0.75)))
        self.assertFalse(self.select((1.7, 0, 0.75)))
        self.bands[-3:] = 0.2
        self.assertFalse(self.select())

    def test_distinct_rim_support(self):
        self.rows[0, 0] = 113
        self.assertEqual(len(_rims(self.gray, self.rows, 0.4)), 1)
        self.rows[:, 14] = 0
        self.assertFalse(self.select())
        self.rows[:, 1] = 12
        self.assertFalse(_rims(self.gray, self.rows, 0.4))

    def test_inconsistent_margins(self):
        self.rgb[:, :40] = (220, 80, 80)
        self.rgb[:, 120:] = (80, 80, 220)
        self.assertFalse(self.select())
