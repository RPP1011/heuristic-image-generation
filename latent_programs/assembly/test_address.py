import itertools
import json
import unittest

import numpy as np

from .address import address
from .range_words import pack, unpack


class AddressTest(unittest.TestCase):
    def test_random_guillotine(self):
        rng = np.random.default_rng(702)
        for _ in range(100):
            boxes = [np.array([0, 0, 0, 31, 31, 31, 0])]
            while len(boxes) < 5:
                i, a = rng.choice(
                    [
                        (i, a)
                        for i, box in enumerate(boxes)
                        for a in range(3)
                        if box[a] < box[a + 3]
                    ]
                )
                left = boxes.pop(i)
                right = left.copy()
                left[a + 3] = rng.integers(left[a], left[a + 3])
                right[a] = rng.integers(left[a + 3] + 1, right[a + 3] + 1)
                boxes.extend([left, right])
            rows, _ = unpack(pack(boxes))
            low = rows[:, None, :3]
            extent = rows[:, None, 3:6] + 1 - low
            points = (low + extent * rng.random((5, 20, 3))).reshape(-1, 3) / 16 - 1
            ids, trace = address(rows, points)
            np.testing.assert_array_equal(ids, np.repeat(np.arange(5), 20))
            self.assertEqual(len(trace), 4)
            self.assertFalse(any(step["fallback"] for step in trace))
            json.dumps(trace, allow_nan=False)
            again, decisions = address(rng.permutation(rows), points)
            self.assertEqual(decisions, trace)
            np.testing.assert_array_equal(ids, again)

    def test_touching_and_outer_faces(self):
        edges = [0, 4, 8, 12, 16, 32]
        boxes = [[a, 0, 0, b - 1, 31, 31, 0] for a, b in itertools.pairwise(edges)]
        ids, _ = address(boxes, [[x / 16 - 1, 0, 0] for x in edges])
        np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4, 4])

    def test_widest_gap(self):
        rows = [[0, 0, z, 31, 31, z, 0] for z in (0, 1, 2, 30, 31)]
        ids, trace = address(rows, [[0, 0, 0], [0, 0, 1 / 32]])
        self.assertEqual(trace[0]["axis"], 2)
        self.assertEqual(trace[0]["gap"], 27)
        self.assertEqual(trace[0]["cut"], 1 / 32)
        np.testing.assert_array_equal(ids, [2, 3])

    def test_pinwheel_without_separating_plane(self):
        boxes = [
            [0, 2, 0, 1, 2, 0, 0],
            [2, 1, 0, 2, 2, 0, 0],
            [1, 0, 0, 2, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [1, 1, 0, 1, 1, 0, 0],
        ]
        rows, _ = unpack(pack(boxes))
        ids, trace = address(rows, rows[:, :3] / 16 - 1)
        self.assertTrue(trace[0]["fallback"])
        np.testing.assert_array_equal(ids, np.arange(5))

    def test_intersection_and_empty(self):
        boxes = [[x, 0, 0, x + 4, 31, 31, 0] for x in range(5)]
        ids, trace = address(boxes, [[-0.75, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(ids, [0, 4])
        empty, same = address(boxes, np.empty((0, 3)))
        self.assertEqual(empty.size, 0)
        self.assertEqual(trace, same)
        self.assertTrue(all(step["fallback"] for step in same))
        json.dumps(trace, allow_nan=False)

    def test_bad_input(self):
        rows = np.zeros((5, 7), int)
        for bad in ([[0, 0]], [[0, 0, np.nan]]):
            with self.assertRaises(ValueError):
                address(rows, bad)
        with self.assertRaises(ValueError):
            address(rows[:-1], np.zeros((1, 3)))
