"""Check competing head explanations and overlapping repeated surface motifs."""

import unittest

import numpy as np

from .part_conflicts import patterned, resolve


def piece(role, rect, parent=None):
    l, t, r, b = rect
    q = np.array([[l, t], [r, t], [r, b], [l, b]])
    return ({"role": role, **({"parent": parent} if parent is not None else {})}, q, "")


class ConflictTests(unittest.TestCase):
    def test_apertures(self):
        rows = [
            piece("person", (30, 30, 48, 55)),
            piece("person_head", (34, 21, 41, 30), 0),
            piece("airplane", (12, 12, 90, 60)),
            piece("cabin_window", (32, 20, 43, 40), 2),
            piece("cabin_window", (48, 20, 58, 40), 2),
            piece("cabin_window", (64, 20, 74, 40), 2),
        ]

        def run(v):
            return resolve(v, [100, 100], (100, 100))

        self.assertIs(run(rows[:-1])[0], rows[0])
        after = run(rows)
        self.assertEqual(len(after), 4)
        self.assertEqual(after[1][0]["parent"], 0)
        disjoint = [rows[0], piece("person_head", (21, 21, 28, 30), 0), *rows[2:]]
        self.assertIs(run(disjoint), disjoint)
        standing = [piece("person", (30, 30, 48, 82)), *rows[1:]]
        self.assertIs(run(standing), standing)
        bed = [*rows[:2], piece("bed", (12, 12, 90, 60)), *rows[3:]]
        self.assertIs(run(bed), bed)

    def test_face_requires_two_ear_and_eye_pairs(self):
        rows = [
            piece("person", (42, 19, 52, 48)),
            piece("cat", (30, 10, 70, 60)),
            piece("cat_head", (38, 17, 55, 34), 1),
            piece("ear", (38, 16, 41, 22), 2),
            piece("ear", (52, 16, 55, 22), 2),
            piece("eye", (41, 23, 43, 25), 2),
            piece("eye", (49, 23, 51, 25), 2),
        ]
        self.assertEqual(len(resolve(rows[:-1], [80, 80], (80, 80))), 6)
        after = resolve(rows, [80, 80], (80, 80))
        self.assertEqual(after[0][0]["role"], "cat")
        self.assertEqual(after[2][0]["parent"], 1)

    def test_vertical_repeat(self):
        rng = np.random.default_rng(42)
        g = rng.integers(0, 255, (100, 100), dtype="u1")
        patch = piece("bottle", (20, 25, 60, 55))[1] / 100
        offers = [(1, [("bottle", patch)], "", {})]
        self.assertFalse(patterned(g, offers))
        g[60:90] = g[25:55]
        self.assertFalse(patterned(g, offers))
        g[25:85] = np.tile(g[25:45], (3, 1))
        self.assertTrue(patterned(g, offers))
