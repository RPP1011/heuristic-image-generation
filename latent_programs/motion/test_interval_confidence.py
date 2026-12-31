import json
import unittest
from types import SimpleNamespace

import numpy as np

from .interval_confidence import confidence


def fixture():
    cams = [SimpleNamespace(center=np.array([j * 0.3, 0.0, -1.0])) for j in range(8)]
    cloud = np.array(
        [
            [128, 128, 128, 0, 0, 9],
            [129, 128, 128, 0, 0, 41],
            [128, 127, 128, 0, 0, 73],
        ],
        np.uint8,
    )
    return cloud, np.zeros(3), 1.0, cams


class ConfidenceTest(unittest.TestCase):
    def test_moved_only_and_source_tags(self):
        args = fixture()
        old = args[0].copy()
        out, trace = confidence(*args, [96, 0, 0], [6, 0, 0])
        self.assertEqual(trace["checked"], 1)
        self.assertEqual(trace["changed"], 1)
        self.assertGreater(out[0, 5], old[0, 5])
        np.testing.assert_array_equal(out[:, :5], old[:, :5])
        np.testing.assert_array_equal(out[:, 5] >> 5, old[:, 5] >> 5)
        np.testing.assert_array_equal(out[1:], old[1:])
        np.testing.assert_array_equal(args[0], old)
        json.dumps(trace, allow_nan=False)

    def test_one_view_cannot_corroborate_itself(self):
        cloud, o, r, cams = fixture()
        cloud[:, 5] &= 31
        _, trace = confidence(cloud, o, r, cams, [0, 0, 0], [0, 0, 0], all_points=True)
        self.assertEqual(trace["agreement"], 0)
        self.assertEqual(trace["checked"], 3)

    def test_geometry_color_parallax_and_track(self):
        args = fixture()
        cloud = args[0]

        def first(q=32):
            return int(confidence(*args, [q, 0, 0], [7, 0, 0])[0][0, 5])

        supported = first()
        self.assertGreater(first(96), first(0))
        cloud[1:, 3:5] = 255
        self.assertLess(first(), supported)
        cloud[1:, 3:5] = 0
        cloud[1:, 2] = 150
        self.assertLess(first(), supported)
        cloud[1:, 2] = 128
        for c in args[3]:
            c.center = args[3][0].center
        self.assertLess(first(), supported)

    def test_noop_and_invalid(self):
        args = fixture()
        out, trace = confidence(*args, [100, 0, 0], [0, 0, 0])
        np.testing.assert_array_equal(out, args[0])
        self.assertFalse(np.shares_memory(out, args[0]))
        self.assertEqual(trace["changed"], 0)
        for bad in [[0, 0], [1, -1, 1], [1, 2, np.nan]]:
            with self.assertRaises(ValueError):
                confidence(*args, bad, [0, 0, 0])
