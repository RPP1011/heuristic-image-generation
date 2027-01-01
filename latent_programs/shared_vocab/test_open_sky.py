"""Replay learned votes, regional controls and background insertion."""

import unittest

import cv2 as cv
import numpy as np

from shared_vocab import open_sky


def field():
    a = np.empty((120, 160, 3), "u1")
    a[:60] = [112, 154, 188] + np.arange(60)[:, None, None]
    a[60:] = np.random.default_rng(1).integers(5, 115, (60, 160, 1))
    return a


def infer(image, rows):
    g = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    return open_sky.refine(rows, (160, 120), g, image, trace=True)


class LearnedSky(unittest.TestCase):
    def test_vote_and_independent_appearance(self):
        image = field()
        [(a, q, t)] = infer(image, [])
        self.assertEqual(a["role"], "sky")
        self.assertGreater(t["margin"], open_sky._program()["minimum"])
        self.assertGreater(t["contour_margin"], 0)
        self.assertLessEqual(len(q), 12)
        self.assertAlmostEqual(q[:, 1].max(), 60, delta=1.5)
        # Hold the grayscale and both learned margins fixed. The warm
        # surface lacks an independent atmospheric or street cue.
        g = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
        self.assertEqual(open_sky.refine([], (160, 120), g, image[:, :, ::-1]), [])

    def test_partial_obstruction_reverses(self):
        image = field()
        image[:, :95] = np.random.default_rng(17).integers(0, 198, (120, 95, 1))
        [(_, q, t)] = infer(image, [])
        [(_, flip, _)] = infer(image[:, ::-1], [])
        self.assertIn("contrast", t["rule"])
        self.assertGreaterEqual(q[:, 0].min(), 80)
        self.assertLessEqual(flip[:, 0].max(), 80)

    def test_keep_foreground_and_no_duplicate(self):
        image = field()
        q = np.array([[0, 65], [64, 65], [50, 115], [0, 115]])
        rows = [
            ({"role": "chair", "form": "wood"}, q, "a"),
            ({"role": "chair_back", "form": "wood", "parent": 0}, q, "b"),
        ]
        after = infer(image, rows)
        self.assertIs(after[1][1], q)
        self.assertEqual(after[2][0]["parent"], 1)
        self.assertEqual(rows[1][0]["parent"], 0)
        self.assertIs(infer(image, after), after)
        self.assertIs(infer(np.zeros_like(image), rows), rows)

    def test_room_and_covered_opening(self):
        image = field()
        q = np.array([[0, 0], [160, 0], [160, 60], [0, 60]])
        for role, outline in (("chair", q), ("wall", q + [0, 60])):
            rows = [({"role": role, "form": "panel"}, outline, "evidence")]
            self.assertIs(infer(image, rows), rows)
