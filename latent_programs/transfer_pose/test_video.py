import unittest

import numpy as np

from .retarget import apply, mapping
from .video import timeline


class VideoTests(unittest.TestCase):
    def test_lerp(self):
        yaw, q = timeline(
            {"keys": [[0, 20, 255, 8], [2, 60, 0, 20], [3, 60, 0, 20]]}, 2
        )
        np.testing.assert_array_equal(yaw, [20, 40, 60, 60])
        np.testing.assert_array_equal(q, [[255, 8], [128, 14], [0, 20], [0, 20]])
        self.assertEqual(q.dtype, np.uint8)

    def test_invalid(self):
        for keys in (
            [],
            [[1, 0, 1]],
            [[0, 0, 1], [0, 0, 2]],
            [[0, 0, 256]],
            [[0, 0, 1.5]],
            [[0, 0, 1], [3600, 0, 0]],
        ):
            with self.assertRaises(ValueError):
                timeline({"keys": keys}, 1)

    def test_match_and_unmatched(self):
        a = {"parent": np.array([2, -1, 1])}
        b = {"parent": np.array([3, 0, -1, -1])}
        idx = mapping(a, b)
        np.testing.assert_array_equal(idx, [2, 0, -1, 1])
        np.testing.assert_array_equal(apply([[45, 50, 60]], idx), [[60, 45, 0, 50]])
        np.testing.assert_array_equal(
            apply(apply([45, 50, 60], idx), mapping(b, a)), [45, 50, 60]
        )

    def test_ambiguous(self):
        a = {"parent": np.array([-1, 0, 0])}
        np.testing.assert_array_equal(mapping(a, a), [0, -1, -1])
