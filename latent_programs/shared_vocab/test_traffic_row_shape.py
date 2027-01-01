"""Separate cabin geometry from agreement and road support."""

import unittest

import numpy as np

from . import traffic_row_shape as tr


class TestTrafficRow(unittest.TestCase):
    def setUp(self):
        self.g = np.full((110, 160), 137, np.uint8)
        self.q = np.array([80.0, 60.0, 28.0, 16.0])
        self.g[52:57, 70:90] = 60
        self.g[57:63, 67:93] = 198
        self.g[63:68, 67:93] = 24
        self.raw = np.array([[*self.q, 0, 2, 1, 1, 1, 4, 4, 5, i] for i in (0, 1)])

    def test_shadow(self):
        self.assertTrue(tr._surface(self.g, None, self.q))
        self.g[68:] = 24
        self.assertFalse(tr._surface(self.g, None, self.q))
        self.assertFalse(tr._rank(self.g, self.raw, 1.0))

    def test_merge(self):
        rows = tr._rank(self.g, self.raw, 1.0)
        self.assertEqual(len(rows), 1)
        self.assertNotEqual(rows[0][-2], rows[0][-1])
        np.testing.assert_allclose(rows[0][1], self.q)

    def test_repeated_road(self):
        self.assertFalse(tr.decide(self.g, self.raw, 0.3))
        self.g[68:] = np.where(np.arange(42)[:, None] % 2, 10, 240)
        self.assertFalse(tr._surface(self.g, None, self.q))

    def test_occupied(self):
        poly = tr.line.outline("car", self.q)
        old = [({"role": "bus", "form": "metal"}, poly, "prior")]
        size = np.array(self.g.shape[::-1])
        offers = [(5.0, [("car", poly / size)], "test", {})]
        self.assertIs(tr.insert(old, size, offers), old)
