"""Projected child attachment, suppression and visual-evidence controls."""

import unittest

import numpy as np

from . import workstation_shape as ws


def frame():
    rng = np.random.default_rng(7)
    gray = np.full((100, 150), 135, "u1")
    gray[18:53, 38:94] = 25
    gray[21:50, 41:91] = rng.integers(150, 230, (29, 50))
    gray[54:66, 38:94] = rng.integers(25, 185, (12, 56))
    q = np.array([[39, 19], [93, 19], [93, 52], [39, 52]], float)
    return gray, q


class WorkstationTest(unittest.TestCase):
    def test_promote_once_and_keep_later_attachments(self):
        gray, q = frame()
        rows = [
            ({"form": "panel"}, q, "anonymous"),
            ({"form": "fabric", "role": "person"}, q + 20, "body"),
            ({"form": "skin", "role": "person_head", "parent": 1}, q + 20, "head"),
        ]
        revised = ws.refine(rows, [150, 100], gray)
        self.assertEqual(
            [a["role"] for a, *_ in revised], ["tv", "display", "person", "person_head"]
        )
        self.assertEqual(revised[1][0]["parent"], 0)
        self.assertEqual(revised[3][0]["parent"], 2)
        self.assertEqual(rows[2][0]["parent"], 1)
        self.assertNotIn("role", rows[0][0])
        self.assertIs(ws.refine(revised, [150, 100], gray), revised)
        traced = ws.refine(
            [({"form": "panel"}, q * 4, {})], [600, 400], gray, trace=True
        )
        for (a, u, t), (b, v, info) in zip(revised[:2], traced, strict=True):
            self.assertEqual(a, b)
            np.testing.assert_allclose(4 * u, v)
            self.assertEqual(t, info["rule"])

    def test_blank_unsupported_and_continuous_rims_are_rejected(self):
        g, q = frame()
        grid = g.copy()
        grid[18:53, :] = 25
        grid[21:50, :] = g[21:50, 41:42]
        grid[:, 38:41] = grid[:, 91:94] = 25
        rows = [({"form": "panel"}, q, "anonymous")]
        bare = g.copy()
        bare[54:, :] = 135
        for image in [np.zeros_like(g), bare, grid]:
            self.assertIs(ws.refine(rows, [150, 100], image), rows)
        labeled = [({"form": "panel", "role": "window_pane"}, q, "pane")]
        self.assertIs(ws.refine(labeled, [150, 100], g), labeled)
        full = rows * 96
        self.assertIs(ws.refine(full, [150, 100], g), full)

    def test_neighbor_must_align_and_supply_independent_support(self):
        g, q = frame()
        self.assertTrue(ws._aligned(q, q + [60, 0]))
        self.assertFalse(ws._aligned(q, q + [60, 50]))
        self.assertFalse(ws._aligned(q, q))
        p = ws._inspect(g, q)
        weak = {**p, "rim": [0, 0, 0]}
        self.assertTrue(ws._pair(p, p))
        self.assertFalse(ws._pair(p, weak))
        self.assertFalse(ws._pair(weak, p))
