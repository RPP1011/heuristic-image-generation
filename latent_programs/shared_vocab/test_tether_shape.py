"""Isolated and repeated sails with and without a horizon, from synthetic edges."""

import unittest

import cv2 as cv
import numpy as np

from . import tether_shape


def _scene(sails, *, ground=True, seed=19):
    field = np.repeat(np.linspace(135, 195, 120)[:, None], 160, axis=1).astype("u1")
    if ground:
        field[79:] = np.random.default_rng(seed).integers(
            40, 130, (41, 160), dtype=np.uint8
        )
    for x, y, radius in sails:
        points = [
            [x - radius, y],
            [x, y - radius],
            [x + radius, y],
            [x, y + radius * 3 // 2],
        ]
        cv.fillConvexPoly(field, np.int32(points), 39)
    return field


class TetherTests(unittest.TestCase):
    def test_sails_independent(self):
        first = (41, 34, 7)
        second = (87, 21, 5)
        for seed in (7, 19):
            shapes = []
            for objects in ([first], [second], [first, second]):
                frame = _scene(objects, seed=seed)
                for mirror in (False, True):
                    source = cv.flip(frame, 1) if mirror else frame
                    results = list(tether_shape.propose(source))
                    self.assertEqual(len(results), len(objects))
                    by_x = []
                    for score, parts in results:
                        [(role, poly)] = parts
                        self.assertTrue(0 < score <= 1)
                        self.assertEqual(role, "kite")
                        self.assertTrue(3 <= len(poly) <= 12)
                        self.assertTrue(np.all((0 < poly) & (poly < 1)))
                        self.assertEqual(len(poly), len(np.unique(poly, axis=0)))
                        if mirror:
                            poly = poly * [-1, 1] + [1, 0]
                        by_x.append(poly * [160, 120])
                    by_x.sort(key=lambda q: q[:, 0].mean())
                    for q, (x, y, _) in zip(by_x, objects, strict=True):
                        np.testing.assert_allclose(
                            q.mean(0), [x + 0.5, y + 0.5], atol=1.5
                        )
                    if not mirror:
                        shapes.append(by_x)
            for j in range(2):
                np.testing.assert_allclose(shapes[j][0], shapes[2][j])

    def test_context_cannot_create_sails(self):
        one = [(41, 34, 7)]
        three = [(41, 34, 7), (87, 21, 5), (119, 49, 9)]
        same = [(x, y, 5) for x, y, _ in three]
        self.assertEqual(
            len(list(tether_shape.propose(_scene(three, ground=False)))), 3
        )
        wires = _scene([])
        cv.line(wires, (40, 10), (55, 52), 50, 1)
        for image in [
            _scene([]),
            _scene(one, ground=False),
            _scene(same, ground=False),
            wires,
            np.zeros((10, 10), "u1"),
            np.random.default_rng(7).integers(0, 255, (120, 160), dtype="u1"),
        ]:
            self.assertFalse(list(tether_shape.propose(image)))

    def test_thin_tail_and_pinched_edge(self):
        crossed = np.int32([[0, 0], [4, 4], [0, 4], [4, 0]])
        simple = tether_shape._simple(crossed)
        self.assertAlmostEqual(cv.contourArea(simple), 16)
        pinch = np.int32([[0, 0], [0, 2], [6, 2], [6, 0], [3, 2], [1, -1]])
        self.assertTrue(cv.isContourConvex(tether_shape._simple(pinch)))

    def test_many_projecting_tips(self):
        angles = np.arange(10) * np.pi / 5
        points = np.c_[np.cos(angles), np.sin(angles)]
        star = np.rint(points * np.tile([12, 4], 5)[:, None]).astype("i4")
        self.assertTrue(tether_shape._many_tips(star))
        self.assertFalse(
            tether_shape._many_tips(np.int32([[4, 1], [8, 6], [4, 10], [0, 6]]))
        )
