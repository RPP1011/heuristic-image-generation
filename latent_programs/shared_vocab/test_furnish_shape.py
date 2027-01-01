"""Room geometry, independent furniture and foreground preservation."""

import unittest

import cv2 as cv
import numpy as np

from .furnish_shape import refine


def bathroom(tiles=False):
    g = np.full((120, 160), 135, "u1")
    g[41:] = 205
    cv.fillPoly(
        g, [np.array([[155, 0], [143, 41], [159, 119], [159, 0]], np.int32)], 85
    )
    if tiles:
        for x in range(8, 140, 20):
            for y in (49, 72, 95):
                cv.rectangle(g, (x, y), (x + 13, y + 13), 132, 2)
    rows = [
        ({"role": "toilet"}, [[66, 60], [99, 60], [99, 91], [66, 91]], "rim"),
        (
            {"role": "toilet_drain", "parent": 0},
            [[81, 78], [88, 78], [88, 83], [81, 83]],
            "drain",
        ),
    ]
    return g, rows


def bedroom():
    g = np.full((120, 160), 110, "u1")
    g[:65, 112:] = 154
    g[65:81, 112:] = 96
    g[:81, 146:151] = 35
    g[:81, 151:] = 186
    g[81:] = 85
    rows = [({"role": "wall"}, [[0, 0], [148, 0], [148, 74], [0, 74]], "coarse")]
    return g, rows


class FurnishTest(unittest.TestCase):
    def test_surface_and_floor(self):
        for tiles in (False, True):
            g, rows = bathroom(tiles)
            after = refine(rows, [160, 120], g, trace=True)
            expected = ["back_wall", "side_wall"] + (["tile_floor"] if tiles else [])
            self.assertEqual([a["role"] for a, _, _ in after[:-2]], expected)
            self.assertEqual(after[-1][0]["parent"], len(expected))
            self.assertEqual(rows[-1][0]["parent"], 0)
            for a, q, t in after[:-2]:
                self.assertEqual(t["inferred_role"], a["role"])
                self.assertTrue(t["uncertain"])
                self.assertTrue(np.all(q >= 0) and np.all(q <= [160, 120]))
            self.assertIs(after[-2][1], rows[0][1])
            self.assertIs(refine(after, [160, 120], g), after)

    def test_split_wall_with_jamb(self):
        g, rows = bedroom()
        after = refine(rows, [160, 120], g)
        self.assertEqual(
            [a["role"] for a, _, _ in after],
            ["back_wall", "side_wall", "door_frame", "doorway"],
        )
        g[:, 144:] = g[:, 143:144]
        self.assertIs(refine(rows, [160, 120], g), rows)

    def test_unrelated_wall_and_broken_return(self):
        g, rows = bathroom(True)
        g[:, 138:] = g[:, 137:138]
        self.assertIs(refine(rows, [160, 120], g), rows)
        g, rows = bedroom()
        child = rows + [({"role": "frame", "parent": 0}, rows[0][1], "frame")]
        self.assertIs(refine(child, [160, 120], g), child)
        unrelated = [
            ({"role": "wall"}, [[0, 85], [145, 85], [145, 120], [0, 120]], "other")
        ]
        self.assertIs(refine(unrelated, [160, 120], g), unrelated)
        self.assertEqual(refine([], [160, 120], g), [])

    def test_desk_requires_independent_edges(self):
        g = np.full((120, 160), 130, "u1")
        cv.line(g, (24, 90), (144, 90), 200, 2)
        screen = [[60, 27], [104, 27], [104, 55], [60, 55]]
        rows = [
            ({"role": "tv"}, screen, "case"),
            (
                {"role": "monitor_stand", "parent": 0},
                [[72, 55], [95, 55], [95, 68], [72, 68]],
                "post",
            ),
        ]
        self.assertIs(refine(rows, [160, 120], g), rows)
        cv.line(g, (36, 68), (136, 68), 200, 2)
        after = refine(rows, [160, 120], g)
        self.assertEqual(
            [a["role"] for a, _, _ in after],
            ["desk", "monitor_shelf", "tv", "monitor_stand"],
        )
        self.assertEqual(after[-1][0]["parent"], 2)
        stripes = np.broadcast_to(g.mean(1)[:, None], g.shape).astype("u1")
        self.assertIs(refine(rows, [160, 120], stripes), rows)
        self.assertIs(refine(after, [160, 120], g), after)
        full = rows + [({}, None, None)] * 94
        self.assertIs(refine(full, [160, 120], g), full)
