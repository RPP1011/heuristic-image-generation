"""Counterfactual silhouette tests for dark, unlabelled bottles."""

import unittest

import cv2 as cv
import numpy as np

from . import flask_shape
from .shape_search import insert_families


def fixture(w, kind="flask", x=71, shade=28):
    g = np.full((106, 160), 189, np.uint8)
    t = 16
    d = w * 0.56
    r = w * 1.45
    h = 9.5 * w
    if kind == "rod":
        r = d
    if kind == "block":
        d = r
    p = np.array(
        [
            [-d, 0],
            [d, 0],
            [d, w * 2.4],
            [r, w * 3.6],
            [r, h],
            [-r, h],
            [-r, w * 3.6],
            [-d, w * 2.4],
        ]
    ) + [x, t]
    cv.fillPoly(g, [np.rint(p).astype("i4")], shade)
    if kind == "open":
        g[: t + 1, x - int(d) : x + int(d) + 1] = shade
    if kind == "break":
        g[t + 4 * w : t + 6 * w] = 160
    return cv.GaussianBlur(g, (3, 3), 0.5)


class FlaskTests(unittest.TestCase):
    def test_multiscale_neck_and_visible_foot(self):
        for w in range(2, 10):
            with self.subTest(width=w):
                g = fixture(w)
                found = flask_shape.detect(g)
                self.assertEqual(len(found), 1)
                score, parts, rule, info = found[0]
                self.assertEqual(
                    [label for label, q in parts], ["bottle", "bottle_neck"]
                )
                self.assertLess(np.ptp(parts[1][1][:, 0]), np.ptp(parts[0][1][:, 0]))
                self.assertTrue(all(np.all((q >= 0) & (q <= 1)) for _, q in parts))
                rows = insert_families([], np.array(g.shape[::-1]), found, trace=True)
                self.assertEqual(rows[1][0]["parent"], 0)
                self.assertGreater(score, 0)
                self.assertIn("heel", rule)
                self.assertGreater(info["neck_width"], 0)

    def test_reject_unclosed_or_unflared_stems(self):
        for kind in ("open", "break", "rod", "block"):
            for w in range(2, 10):
                with self.subTest(kind=kind, width=w):
                    self.assertEqual(flask_shape.detect(fixture(w, kind)), [])

    def test_lower_walls_must_continue_to_a_visible_heel(self):
        g = fixture(6)
        outline = flask_shape.detect(g)[0][1][0][1] * g.shape[::-1]
        self.assertGreater(flask_shape.lower_flanks(g, outline), 25)
        y = int(outline[:, 1].max())
        g[y - 13 : y, :72] = 28
        self.assertLess(flask_shape.lower_flanks(g, outline), 25)

    def test_resolution_and_position(self):
        g = fixture(5, x=105)
        a = flask_shape.detect(g)
        b = flask_shape.detect(
            cv.resize(g, None, fx=4, fy=4, interpolation=cv.INTER_NEAREST)
        )
        self.assertEqual(len(a), 1)
        np.testing.assert_allclose(a[0][1][0][1], b[0][1][0][1])

    def test_blank_and_small(self):
        for size in [(12, 13), (160, 160), (160, 4), (25, 600)]:
            self.assertEqual(flask_shape.detect(np.full(size, 17, "u1")), [])
