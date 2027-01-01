"""Aperture, periodicity and part-ownership controls for the blind study."""

import unittest

import numpy as np

from .blind_shape import _rect, refine


def scene():
    y, x = np.indices((120, 160))
    g = np.full(y.shape, 52, "u1")
    panels = []
    for start in (19, 59, 99):
        mask = (x >= start) & (x < start + 30) & (y >= 8) & (y < 76)
        g[mask] = (150 + 60 * np.cos(2 * np.pi * y[mask] / 4.3)).astype("u1")
        panels.append(
            (
                {"role": "horizontal_slats"},
                _rect(start, 8, start + 30, 76),
                "independent",
            )
        )
    return g, panels


def resolve(g, rows):
    return refine(rows, (160, 120), g, np.repeat(g[..., None], 3, axis=2), trace=True)


class BlindStudy(unittest.TestCase):
    def test_assembly(self):
        g, rows = scene()
        rows.extend(
            [
                ({"role": "desk"}, _rect(10, 87, 130, 114), "desk"),
                ({"role": "leg", "parent": 3}, _rect(21, 92, 26, 116), "leg"),
            ]
        )
        revised = resolve(g, rows)
        self.assertEqual(revised[0][0]["role"], "window_blinds")
        self.assertEqual([a.get("parent") for a, q, t in revised[1:4]], [0, 0, 0])
        self.assertEqual(revised[-1][0]["parent"], 4)
        self.assertEqual(rows[-1][0]["parent"], 3)
        self.assertIs(resolve(g, revised), revised)
        self.assertAlmostEqual(revised[0][2]["pitch"], 4.3, delta=0.2)

    def test_shuffle_and_flat(self):
        g, rows = scene()
        for gray in (np.full_like(g, 235), np.random.default_rng(12).permutation(g)):
            self.assertIs(resolve(gray, rows), rows)

    def test_anchor(self):
        g, _rows = scene()
        g[:, 59:89] = 52  # Two separate panels and a wide break.
        window = [({"role": "window"}, _rect(12, 1, 145, 84), "aperture")]
        r = resolve(g, window)
        self.assertEqual(r[1][0]["role"], "window_blinds")
        self.assertEqual(r[1][0]["parent"], 0)
        self.assertTrue(all(a.get("parent") == 1 for a, q, t in r[2:]))

    def test_outdoor(self):
        g, rows = scene()
        rows.append(({"role": "sky"}, _rect(0, 0, 160, 60), "sky"))
        self.assertIs(resolve(g, rows), rows)
