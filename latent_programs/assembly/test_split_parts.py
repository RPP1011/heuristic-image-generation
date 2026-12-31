"""Synthetic contact, alternative axes, and deterministic tree replay."""

import json
import unittest
from itertools import product

import numpy as np

from assembly.split_parts import divide


def structure():
    # A solid two-layer plate touching four separate sparse branches.
    plate = np.array(list(product(range(16), range(2), range(16))))
    stem = np.array(list(product(range(2), range(-7, 0), range(2))))
    stems = [stem + [x, 0, z] for x, z in product((0, 14), repeat=2)]
    return np.vstack([*stems, plate]), np.repeat(
        np.arange(5), [len(stem)] * 4 + [len(plate)]
    )


class SplitTests(unittest.TestCase):
    def test_weak_junction_before_solid(self):
        xyz, expected = structure()
        for shift in range(3):
            actual, trace = divide(np.roll(xyz, shift, axis=1))
            self.assertEqual(trace[0]["axis"], (1 + shift) % 3)
            self.assertTrue(all(s["crossing"] == 0 for s in trace[1:]))
            for i in range(5):
                self.assertEqual(len(np.unique(actual[expected == i])), 1)
            np.testing.assert_array_equal(np.unique(actual), np.arange(5))

    def test_disconnected_before_internal_cut(self):
        cube = np.array(list(np.ndindex(5, 7, 6)))
        xyz = np.vstack([cube, cube + [8, 1, 0]])
        labels, trace = divide(xyz, 2)
        self.assertEqual(trace[0]["crossing"], 0)
        np.testing.assert_array_equal(labels, np.repeat([0, 1], len(cube)))

    def test_replay_and_nested_budget(self):
        rng = np.random.default_rng(17)
        xyz = rng.permutation(np.array(list(np.ndindex(7, 9, 8)))) / 16
        start = xyz.copy()
        labels, trace = divide(xyz, 7)
        np.testing.assert_array_equal(xyz, start)
        self.assertEqual(len(trace), 6)
        paths = {"": np.arange(len(xyz))}
        for cut in json.loads(json.dumps(trace, allow_nan=False)):
            ids = paths.pop(cut["path"])
            low = xyz[ids, cut["axis"]] <= cut["cut"]
            self.assertEqual(cut["sizes"], [int(low.sum()), int((~low).sum())])
            paths[cut["path"] + "0"] = ids[low]
            paths[cut["path"] + "1"] = ids[~low]
        for i, key in enumerate(sorted(paths)):
            np.testing.assert_array_equal(labels[paths[key]], i)
        for count in range(1, 8):
            self.assertEqual(divide(xyz, count)[1], trace[: count - 1])

    def test_small_and_invalid(self):
        points = np.arange(12).reshape(4, 3)
        labels, trace = divide(points[:1], 1)
        np.testing.assert_array_equal(labels, [0])
        self.assertEqual(trace, [])
        np.testing.assert_array_equal(np.unique(divide(points, 4)[0]), np.arange(4))
        for bad, count in [
            (points, 5),
            (points, 0),
            (points[:, :2], 2),
            (np.full((8, 3), np.nan), 2),
            (np.zeros((9, 3)), 2),
        ]:
            with self.assertRaises(ValueError):
                divide(bad, count)
