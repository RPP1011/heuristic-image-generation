"""Persistence across a turn, packing and visibility metric checks."""

import unittest

import numpy as np

from . import return_eval as ev
from . import sightline as sl
from .program import Scene
from .test_locked import camera, cloud_at


class DirectionTest(unittest.TestCase):
    def test_axis_and_roundtrip(self):
        for d in np.vstack((np.eye(3), -np.eye(3))):
            np.testing.assert_array_equal(sl.unpack(sl.pack(d)), d)
        for d in np.random.default_rng(718).normal(size=(512, 3)):
            code = sl.pack(d)
            self.assertEqual(len(code), 4)
            self.assertGreater(sl.unit(d) @ sl.unpack(code), np.cos(np.deg2rad(1)))
        for d in ([1, 2], [0, 0, 0], [np.nan, 1, 2]):
            with self.assertRaises(ValueError):
                sl.pack(d)
        for code in ("80ff", "0080", "", "abcd00", "xy"):
            with self.assertRaises(ValueError):
                sl.unpack(code)

    def test_return_without_reselection(self):
        front = camera()
        back = camera()
        back.rotation = np.diag([-1, 1, -1])
        back.center[2] = 4
        scene = Scene(cloud_at(range(94, 165)))
        cmd = {"path": "!808080/64", "direction": sl.pack([0, 0, -1])}
        args = (scene, np.array([0, 0, 2]), 2.0, [front] * 8)
        a, (first,), (start,) = sl.draw(*args, front, [cmd])
        b, (middle,), (away,) = sl.draw(*args, back, [cmd])
        _, (last,), (end,) = sl.draw(*args, front, [cmd])
        self.assertTrue(start["show"] and end["show"])
        self.assertFalse(away["show"])
        self.assertEqual(len(start["ids"]), 64)
        self.assertEqual(start["ids"], away["ids"])
        self.assertEqual(start, end)
        self.assertTrue((first != a).any())
        np.testing.assert_array_equal(b, middle)
        np.testing.assert_array_equal(first, last)

    def test_consecutive_only(self):
        def row(k, j, seen):
            return {
                "query": k,
                "view": j,
                "visible": seen,
                "local": 8,
                "peak": 32,
                "blockers": 3,
                "scores": {"always": 1, "combined": 1 if seen else -1},
            }

        rows = [
            row(0, 2, False),
            row(0, 8, True),
            row(1, 2, False),
            row(1, 5, True),
            row(1, 8, False),
            row(1, 11, True),
        ]
        self.assertEqual(ev.episodes(rows), [(2, 3)])
        for m, expected in (("always", (0.5, 0.5, 0)), ("combined", (1, 1, 1))):
            scores = ev.metrics(rows, m)
            self.assertEqual(
                tuple(scores[k] for k in ("auc", "balanced", "return")), expected
            )
