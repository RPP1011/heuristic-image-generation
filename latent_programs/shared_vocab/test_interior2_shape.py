"""Exercise placement and rejection of bilateral kitchen runs."""

import unittest

import cv2 as cv
import numpy as np

from .interior2_shape import refine


def kitchen():
    image = np.full((120, 160), 144, np.uint8)
    for x, r in [(12, 60), (99, 148)]:
        for level in (30, 57, 88):
            cv.line(image, (x, level), (r, level), 20, 2)
        for column in (x, x + 20, r):
            cv.line(image, (column, 3), (column, 29), 80, 2)
            cv.line(image, (column, 60), (column, 88), 70, 2)
    cv.line(image, (61, 10), (98, 10), 60, 2)
    oven = np.array([[58, 44], [101, 44], [101, 91], [58, 91]], float)
    door = np.array([[61, 59], [98, 59], [98, 86], [61, 86]], float)
    return image, [
        ({"role": "oven"}, oven, None),
        ({"role": "oven_door", "parent": 0}, door, None),
    ]


class KitchenTest(unittest.TestCase):
    def test_rails_and_panels(self):
        g, rows = kitchen()
        out = refine(rows, [160, 120], g, trace=True)
        names = [a["role"] for a, q, t in out]
        self.assertIn("backsplash", names)
        self.assertIn("upper_cabinets", names)
        self.assertEqual(names.count("base_cabinets"), 2)
        self.assertIn("countertop", names)
        self.assertEqual(names[-2:], ["oven", "oven_door"])
        self.assertEqual(out[-1][0]["parent"], len(out) - 2)
        self.assertEqual(rows[-1][0]["parent"], 0)
        self.assertIs(refine(out, [160, 120], g), out)
        for a, q, t in out[:-2]:
            self.assertEqual(a["role"], t["inferred_role"])
            self.assertTrue((q >= 0).all() and (q <= [160, 120]).all())
        self.assertEqual(np.shape(out[names.index("upper_cabinets")][1]), (8, 2))

    def test_no_context_no_inference(self):
        g, rows = kitchen()
        self.assertFalse(refine([], [160, 120], g))
        self.assertIs(refine(rows, [160, 120], np.full_like(g, 120)), rows)
        for cut in (np.s_[:, :63], np.s_[:, 95:], np.s_[:53, :]):
            without = g.copy()
            without[cut] = 144
            self.assertIs(refine(rows, [160, 120], without), rows)
        padded = [({}, None, None)] * 94
        full = rows + padded
        self.assertIs(refine(full, [160, 120], g), full)
