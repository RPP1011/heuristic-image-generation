"""Test that layer deduplication preserves foreground and child ownership."""

import unittest

import cv2 as cv
import numpy as np

from .dim_room_shape import refine


def scene():
    g = np.full((114, 160), 8, "u1")
    frame = np.array([[15, 12], [132, 8], [136, 70], [18, 72]], float)
    pane = np.array([[20, 17], [75, 14], [76, 64], [22, 67]], float)
    other = np.array([[81, 14], [126, 12], [130, 63], [82, 64]], float)
    for q in (pane, other):
        cv.fillConvexPoly(g, q.astype("i4"), 40)
    person = np.array([[90, 80], [124, 80], [124, 113], [90, 113]], float)
    return g, [
        ({"role": "window", "form": "frame"}, 2 * frame, "frame"),
        ({"role": "window_pane", "parent": 0}, 2 * pane, "pane"),
        ({"role": "window_pane", "parent": 0}, 2 * other, "second"),
        ({"form": "panel"}, 2 * pane + 1, "coarse"),
        ({"role": "person"}, 2 * person, "person"),
        ({"role": "person_head", "parent": 4}, 2 * person, "head"),
    ]


def apply(g, rows):
    return refine(rows, (320, 228), g, np.repeat(g[..., None], 3, axis=2), trace=True)


class DimRoomStudy(unittest.TestCase):
    def test_perspective_and_reindex(self):
        g, rows = scene()
        for z in (
            g,
            cv.GaussianBlur(g, (3, 3), 0.9),
            cv.convertScaleAbs(g, alpha=0.65, beta=8),
        ):
            result = apply(z, rows)
            self.assertEqual(
                [t for a, q, t in result], ["frame", "pane", "second", "person", "head"]
            )
            self.assertEqual(result[-1][0]["parent"], 3)
            self.assertEqual(rows[-1][0]["parent"], 4)
            self.assertIs(apply(z, result), result)

    def test_no_boundary(self):
        g, rows = scene()
        for z in (
            np.full_like(g, 80),
            np.random.default_rng(4).permutation(g.ravel()).reshape(g.shape),
        ):
            self.assertIs(apply(z, rows), rows)

    def test_grounded_panel(self):
        g, rows = scene()
        for field in ({"role": "display"}, {"parent": 0}):
            rows[3] = ({"form": "panel", **field}, rows[3][1], "owned")
            self.assertIs(apply(g, rows), rows)
        g, rows = scene()
        rows.append(({"role": "frame", "parent": 3}, rows[3][1], "owned"))
        self.assertIs(apply(g, rows), rows)

    def test_foreground_conflict(self):
        g, rows = scene()
        rr = [*rows[:3], ({"role": "bed"}, rows[3][1] + [0, 65], "fabric"), rows[3]]
        self.assertIs(apply(g, rr), rr)

    def test_nonmatching_geometry(self):
        g, rows = scene()
        rows[3] = ({"form": "panel"}, rows[3][1] + [0, 80], "coarse")
        self.assertIs(apply(g, rows), rows)
