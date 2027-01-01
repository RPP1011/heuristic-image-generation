"""Control the light, supports, independent panes and latent ownership."""

import unittest

import numpy as np

from .sash_shape import refine


def opening(count=2):
    g = np.full((120, 160), 95, "u1")
    for k in range(count):
        x = 35 + 39 * k
        g[7:77, x - 3 : x + 36] = 35
        g[10:74, x : x + 33] = 245
    return g


def resolve(g, rows):
    return refine(rows, (320, 240), g, np.repeat(g[..., None], 3, axis=2), trace=True)


class SashShape(unittest.TestCase):
    def test_pair_and_parent_shift(self):
        q = np.array([[0, 0], [320, 0], [320, 240], [0, 240]])
        table = q / 4 + [0, 170]
        rows = [
            ({"role": "wall"}, q, "wall"),
            ({"role": "table"}, table, "table"),
            ({"role": "leg", "parent": 1}, table, "leg"),
        ]
        result = resolve(opening(), rows)
        self.assertEqual(
            [a["role"] for a, q, t in result],
            [
                "wall",
                "window",
                "window_pane",
                "window_pane",
                "window_mullion",
                "table",
                "leg",
            ],
        )
        self.assertEqual([a["parent"] for a, q, t in result[2:5]], [1, 1, 1])
        self.assertEqual(result[-1][0]["parent"], 5)
        self.assertEqual(rows[-1][0]["parent"], 1)
        np.testing.assert_array_equal(
            result[4][1], [[136, 20], [148, 20], [148, 148], [136, 148]]
        )
        self.assertIs(resolve(opening(), result), result)
        self.assertTrue(result[1][2]["uncertain"])

    def test_single_and_mirror(self):
        for g, x in [(opening(1), 35), (opening(1)[:, ::-1], 92)]:
            rows = resolve(g, [])
            self.assertEqual(len(rows), 2)
            np.testing.assert_array_equal(rows[1][1].min(0), [2 * x, 20])

    def test_structure_required(self):
        g = opening()
        no_sill = g.copy()
        no_sill[74:, 35:107] = 245
        for gray in (
            np.full_like(g, 245),
            no_sill,
            np.random.default_rng(19).permutation(g),
        ):
            rows = []
            self.assertIs(resolve(gray, rows), rows)

    def test_preserve_foreground(self):
        rows = [
            (
                {"role": "display"},
                np.array([[70, 20], [136, 20], [136, 148], [70, 148]]),
                "display",
            )
        ]
        self.assertIs(resolve(opening(1), rows), rows)

    def test_small_crown_only_in_front_of_a_pair(self):
        crown = np.array(
            [[72, 85], [84, 70], [102, 82], [114, 78], [112, 100], [80, 108]]
        )
        rows = [({"role": "canopy"}, crown, "leaves")]
        result = resolve(opening(), rows)
        self.assertEqual(
            [a["role"] for a, _, _ in result],
            ["window", "window_pane", "window_pane", "window_mullion", "canopy"],
        )
        self.assertIs(resolve(opening(1), rows), rows)
        large = [({"role": "canopy"}, (crown - [72, 70]) * 3 + [72, 25], "leaves")]
        self.assertIs(resolve(opening(), large), large)
        hard = [({"role": "display"}, crown, "panel")]
        self.assertIs(resolve(opening(), hard), hard)
