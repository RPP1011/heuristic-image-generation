"""Check which measured surfaces justify adding parts to a sanitary pan."""

import unittest

import cv2 as cv
import numpy as np

from .folds_shape import refine


def fixture(angle=0, scale=1):
    g = np.full((128, 144), 68, "u1")
    cv.rectangle(g, (44, 32), (100, 96), 202, -1)
    cv.rectangle(g, (57, 39), (87, 89), 150, -1)
    cv.circle(g, (72, 64), 5, 35, -1)
    matrix = cv.getRotationMatrix2D((72, 64), angle, 1.0)
    gray = cv.warpAffine(g, matrix, g.shape[::-1], borderValue=68)
    angle = np.arange(12) * np.pi / 6
    unit = np.stack([np.cos(angle), np.sin(angle)], 1)
    center = np.array([72.5, 64.5])
    rows = [
        ({"role": "toilet", "form": "clay"}, (center + 32 * unit) * scale, "pan"),
        (
            {"role": "toilet_drain", "parent": 0, "form": "frame"},
            (center + 5 * unit) * scale,
            "hole",
        ),
        ({"role": "chair", "form": "wood"}, (10 + 4 * unit) * scale, "other"),
        (
            {"role": "seat", "parent": 2, "form": "fabric"},
            (10 + 3 * unit) * scale,
            "surface",
        ),
    ]
    return rows, np.asarray(g.shape[::-1]) * scale, gray


class TestFolds(unittest.TestCase):
    def test_oblique_pan(self):
        for angle in (-36, 0, 27):
            rows, size, g = fixture(angle, 4)
            after = refine(rows, size, g, None, trace=True)
            self.assertEqual(len(after), 7)
            self.assertEqual(
                [a["role"] for a, q, t in after[1:4]],
                ["footrest", "footrest", "toilet_bowl"],
            )
            for a, q, t in after[1:4]:
                self.assertEqual(a["parent"], 0)
                self.assertEqual(t["inferred_role"], a["role"])
                self.assertLessEqual(len(q), 12)
                self.assertTrue(np.all(q >= 0) and np.all(q <= size))
            self.assertEqual(after[-1][0]["parent"], 5)
            self.assertEqual(rows[-1][0]["parent"], 2)
            self.assertIs(refine(after, size, g, None), after)

    def test_missing_drain_or_surface(self):
        r, size, g = fixture()
        lone = r[:1]
        self.assertIs(refine(lone, size, g, None), lone)
        self.assertIs(refine(r, size, np.zeros_like(g), None), r)
        r[1][0]["parent"] = 2
        self.assertIs(refine(r, size, g, None), r)

    def test_double_lip(self):
        rows, size, g = fixture()
        for x in range(44, 101):
            front = round(64 + np.sqrt(32**2 - (x - 72) ** 2))
            g[front + 1 :, x] = 68
            g[front + 1 : front + 17, x] = 110
            g[front + 17 : front + 21, x] = 192
        parts = refine(rows, size, g, None)
        bases = [q for p, q, t in parts if p["role"] == "toilet_base"]
        self.assertEqual(len(bases), 1)
        self.assertGreater(bases[0][:, 1].max(), 108)

    def test_displaced_drain(self):
        rows, size, g = fixture()
        binding, p, rule = rows[1]
        rows[1] = binding, p + [20, 0], rule
        self.assertIs(refine(rows, size, g, None), rows)

    def test_one_ledge(self):
        r, size, g = fixture()
        g[:, 87:] = 68
        self.assertIs(refine(r, size, g, None), r)
