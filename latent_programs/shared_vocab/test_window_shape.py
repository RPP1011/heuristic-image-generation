"""Paired and cross-divided windows and nearby geometric negatives."""

import unittest

import cv2
import numpy as np

from .window_shape import propose


def frame(vertical=True, horizontal=False):
    y, x = np.indices((120, 160))
    gray = np.full((120, 160), 65, "u1")
    gray[17:100, 36:126] = 24
    pane = (x >= 41) & (x <= 120) & (y >= 22) & (y <= 94)
    if vertical:
        pane &= abs(x - 80) > 2
    if horizontal:
        pane &= abs(y - 58) > 2
    scene = 182 + 35 * np.sin(y * 0.18) + 20 * np.cos(x * 0.33)
    gray[pane] = scene[pane]
    return gray


class WindowShape(unittest.TestCase):
    def test_panes(self):
        for g, number in [
            (frame(), 2),
            (frame()[:, ::-1], 2),
            (frame(False, True), 2),
            (frame(True, True), 4),
        ]:
            [(confidence, parts)] = propose(g)
            self.assertGreater(confidence, 0.8)
            self.assertEqual(
                [name for name, q in parts], ["window"] + ["window_pane"] * number
            )
            q = parts[0][1]
            np.testing.assert_allclose(q.min(0), [35, 17], atol=4)
            np.testing.assert_allclose(q.max(0), [125, 99], atol=4)
            for _, pane in parts[1:]:
                self.assertEqual(len(pane), 4)
                for xy in pane:
                    self.assertGreaterEqual(
                        cv2.pointPolygonTest(q.astype("f"), tuple(xy), False), 0
                    )

    def test_undivided_artwork(self):
        self.assertFalse(list(propose(frame(False, False))))

    def test_partial_divider(self):
        g = frame(False, False)
        g[22:58, 78:83] = 24
        self.assertFalse(list(propose(g)))

    def test_blank(self):
        self.assertFalse(list(propose(np.full((115, 160), 127, "u1"))))

    def test_stacked_shelves(self):
        g = frame(False, False)
        g[20:97, 39:123] = 21
        for x in [41, 65, 100]:
            g[36:50, x : x + 18] = 181
        for x in [43, 54, 76, 101]:
            g[70:90, x : x + 10] = 192
        self.assertFalse(list(propose(g)))
