"""Controlled checks of the geometric relationship of a sink to its drain."""

import unittest

import cv2 as cv
import numpy as np

from .washbasin_shape import propose


def basin(tilt=0.5, drain=True):
    y, x = np.indices((110, 160))
    radius = np.hypot((x - 65) / 32, (y - 51) / (32 * tilt))
    bowl = np.where(radius < 1, 210 - 36 * radius**2, 80)
    bowl[(0.87 < radius) & (radius < 1.02)] = 236
    if drain:
        bowl[np.hypot((x - 65) / 2.5, (y - 57) / 1.65) < 1] = 27
    return cv.GaussianBlur(np.uint8(bowl), (3, 3), 0.7)


class WashbasinTest(unittest.TestCase):
    def test_drain_follows_basin(self):
        for frame, x in [
            (basin(), 65.5),
            (basin()[:, ::-1], 94.5),
            (basin(0.62), 65.5),
        ]:
            rows = list(propose(frame))
            self.assertEqual(len(rows), 1)
            score, parts = rows[0]
            self.assertTrue(0 < score <= 1)
            shapes = dict(parts)
            self.assertEqual(parts[0][0], "sink")
            shell = shapes["sink"]
            hole = shapes["sink_drain"]
            np.testing.assert_allclose(hole.mean(0), [x, 57.5], atol=0.6)
            np.testing.assert_allclose(shell.mean(0), [x, 51.5], atol=4)
            for _, q in parts:
                self.assertLessEqual(len(q), 12)
                self.assertTrue(np.all((q >= 0) & (q <= frame.shape[::-1])))
            for p in hole:
                self.assertGreater(
                    cv.pointPolygonTest(shell.astype("f"), tuple(p), False), 0
                )

    def test_inner_rim_supports_a_separate_recess(self):
        y, x = np.mgrid[:110, :160]
        radius = np.hypot(y - 49, x - 80) / 14
        g = np.where(radius < 1, 210 - 115 * radius**4, 245)
        g[radius > 1.26] = 65
        g[np.hypot(y - 54, x - 80) < 1.5] = 35
        [(_, parts)] = propose(cv.GaussianBlur(g.astype("u1"), (3, 3), 0.6))
        self.assertEqual(
            [name for name, _ in parts], ["sink", "sink_basin", "sink_drain"]
        )
        for (_, outer), (_, inner) in zip(parts, parts[1:]):
            for point in inner:
                self.assertGreater(
                    cv.pointPolygonTest(outer.astype("f"), tuple(point), False), 0
                )
        self.assertNotIn("sink_basin", dict(next(propose(basin()))[1]))

    def test_needs_a_compact_hole(self):
        blank = basin(drain=False)
        self.assertFalse(list(propose(blank)))
        cv.line(blank, (55, 57), (75, 57), 25, 2)
        self.assertFalse(list(propose(blank)))

    def test_needs_a_rim(self):
        flat = np.full((110, 160), 205, "u1")
        cv.ellipse(flat, (65, 57), (2, 1), 0, 0, 360, 25, -1)
        self.assertFalse(list(propose(flat)))

    def test_unrelated_mark_outside_sink(self):
        frame = basin(drain=False)
        cv.ellipse(frame, (116, 57), (2, 1), 0, 0, 360, 0, -1)
        self.assertFalse(list(propose(frame)))
