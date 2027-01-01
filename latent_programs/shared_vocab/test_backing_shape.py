"""Surface ownership and geometry checks for exposed room planes."""

import unittest

import numpy as np

from .backing_shape import refine


def room():
    g = np.full((100, 160), 130, "u1")
    g[:62, 38:122] = 215
    g[62:] = np.indices((38, 160)).sum(0) // 4 % 2 * 160 + 45
    rows = [
        (
            {"form": "frame", "role": "tv"},
            np.array([[50, 43], [98, 43], [98, 65], [50, 65]]),
            "tv",
        ),
        (
            {"form": "panel", "role": "display", "parent": 0},
            np.array([[53, 45], [94, 45], [94, 62], [53, 62]]),
            "picture",
        ),
    ]
    return g, rows


class BackingTest(unittest.TestCase):
    def test_visible_sides_and_opening(self):
        gray, rows = room()
        after = refine(rows, [160, 100], gray, trace=True)
        self.assertEqual(
            [a["role"] for a, _, _ in after],
            ["wall", "wall", "window", "tv", "display"],
        )
        self.assertEqual(after[-1][0]["parent"], 3)
        self.assertEqual(rows[-1][0]["parent"], 0)
        self.assertIs(after[-1][1], rows[-1][1])
        self.assertIs(after[-2][1], rows[-2][1])
        for part, q, detail in after[:3]:
            self.assertTrue(detail["uncertain"])
            self.assertEqual(detail["inferred_role"], part["role"])
            self.assertAlmostEqual(q[:, 1].max(), 62, delta=4)
        self.assertIs(refine(after, [160, 100], gray), after)

    def test_dark_inset_is_not_an_opening(self):
        gray, rows = room()
        after = refine(rows, [160, 100], 255 - gray)
        self.assertEqual(
            [a["role"] for a, _, _ in after], ["wall", "wall", "tv", "display"]
        )

    def test_reject_outdoor_anchor_and_flat_field(self):
        gray, rows = room()
        self.assertIs(refine(rows, [160, 100], np.full_like(gray, 130)), rows)
        fridge = [({"role": "refrigerator", "form": "metal"}, rows[0][1], "fridge")]
        self.assertIs(refine(fridge, [160, 100], gray), fridge)

    def test_preserve_piece_budget(self):
        gray, rows = room()
        full = rows * 48
        self.assertIs(refine(full, [160, 100], gray), full)
        self.assertEqual(len(refine(full[:-1], [160, 100], gray)), 96)
