"""Controls for linking complementary head and body searches."""

import unittest
from unittest.mock import patch

import numpy as np

from . import paired_shape as ps

SHAPE = (120, 160)
SIZE = np.array(SHAPE[::-1])
HEAD = np.array([[4.3, 80, 34, 10, 1, 2, 1]])
MEASURED = np.array([[0.8, 4.8, 2.32, 0.1]])
WINDOWS = np.array([[0.7, 80, 28, 71]])


class Correspondence(unittest.TestCase):
    def test_compatible_frames(self):
        peak, extent, support = next(ps.links(SHAPE, HEAD, MEASURED, SHAPE, WINDOWS))
        np.testing.assert_array_equal(peak, HEAD[0])
        np.testing.assert_array_equal(extent, MEASURED[0, 1:])
        self.assertEqual(support, 0.7)
        doubled = HEAD.copy()
        doubled[:, 1:4] *= 2
        self.assertEqual(
            len(list(ps.links((240, 320), doubled, MEASURED, SHAPE, WINDOWS))), 1
        )
        for offset in [[0, 20, 0, 0], [0, 0, 24, 0], [0, 0, 0, 100]]:
            self.assertFalse(
                list(ps.links(SHAPE, HEAD, MEASURED, SHAPE, WINDOWS + offset))
            )

    def test_displacement_disambiguates_repetitive_edges(self):
        args = ([], SIZE, SHAPE, (np.zeros(SHAPE, "u1"), HEAD), MEASURED, WINDOWS)
        with patch.object(ps, "localize", return_value=(2.6, 2.6)):
            self.assertFalse(ps.detect(*args))
            self.assertEqual(len(ps.detect(*args, control=True)), 1)
        with patch.object(ps, "localize", return_value=(2.6, 0.3)):
            result = ps.detect(*args)
        scene = ps.insert([], SIZE, result, trace=True)
        self.assertEqual([a["role"] for a, q, t in scene], ["person", "person_head"])
        self.assertEqual(scene[1][0]["parent"], 0)
        self.assertIn("shifted", scene[0][2])
        self.assertFalse(ps.detect(scene, *args[1:]))

    def test_no_peak_or_no_window(self):
        self.assertFalse(list(ps.links(SHAPE, HEAD, MEASURED, SHAPE, [])))
        self.assertFalse(ps.detect([], SIZE, SHAPE, (None, []), [], WINDOWS))
