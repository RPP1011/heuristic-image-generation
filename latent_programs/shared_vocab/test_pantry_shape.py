"""Isolated structural tests for two-door appliance proposals."""

import unittest

import cv2 as cv
import numpy as np

from . import pantry_shape


def front(width=40, value=185, x=54):
    g = np.full((130, 160), 95, "u1")
    g[11 : 11 + 2 * width, x : x + width] = value
    y = 11 + round(0.63 * width)
    g[y : y + 2, x : x + width] = 8
    return g


class PantryShapeTest(unittest.TestCase):
    def test_divider_and_doors_share_measured_boundaries(self):
        for w, c, x in [(30, 40, 81), (40, 185, 54), (52, 225, 16)]:
            with self.subTest(w=w, c=c):
                [(score, parts)] = list(pantry_shape.propose(front(w, c, x)))
                self.assertTrue(0 < score <= 1)
                self.assertEqual(
                    [name for name, _ in parts],
                    ["refrigerator", "upper_door", "lower_door", "door_divider"],
                )
                shell, upper, lower, divider = [poly for _, poly in parts]
                np.testing.assert_allclose(shell.min(0), (x, 11), atol=2)
                np.testing.assert_allclose(shell.max(0), (x + w, 11 + 2 * w), atol=2)
                np.testing.assert_allclose(divider[:2], upper[[3, 2]])
                np.testing.assert_allclose(divider[[3, 2]], lower[:2])
                self.assertAlmostEqual(
                    divider[:, 1].mean(), 12 + round(0.63 * w), delta=2
                )

    def test_bare_joint_or_equal_panels_do_not_identify_an_appliance(self):
        bare = front()
        bare[11:91, :] = 185
        bare[36:38, 54:94] = 8
        uninterrupted = front()
        uninterrupted[36:38, 54:94] = 185
        halves = uninterrupted.copy()
        halves[51:53, 54:94] = 8
        shelves = front()
        shelves[41:90:6, 54:94] = 8
        for im in [bare, uninterrupted, halves, shelves]:
            self.assertEqual(list(pantry_shape.propose(im)), [])

    def test_common_stops_required_for_adjoining_panel(self):
        g = front()
        g[38:91, 12:52] = 185
        [(_, parts)] = list(pantry_shape.propose(g))
        self.assertEqual(len(parts), 4)
        g[11:36, 12:52] = 185
        g[16:36, 12:52] = 38
        g[20:24, 12:52] = 160
        g[36:38, 12:52] = 8
        for im in [g, g[:, ::-1].copy()]:
            [(_, parts)] = list(pantry_shape.propose(im))
            self.assertEqual(parts[-1][0], "adjacent_panel")
            self.assertAlmostEqual(np.ptp(parts[0][1][:, 0]), 82, delta=3)

    def test_adjacent_independent_units_keep_separate_extents(self):
        g = front()
        g[:, :52] = front(x=12)[:, :52]
        fits = list(pantry_shape.propose(g))
        self.assertEqual(len(fits), 2)
        for _, parts in fits:
            self.assertEqual(len(parts), 4)
            self.assertAlmostEqual(np.ptp(parts[0][1][:, 0]), 40, delta=2)

    def test_mild_blur_and_gain(self):
        g = front()
        for im in [cv.GaussianBlur(g, (3, 3), 0.65), (g * 1.10).astype("u1")]:
            [(_, parts)] = list(pantry_shape.propose(im))
            np.testing.assert_allclose(parts[0][1].mean(0), (74, 51), atol=2)

    def test_empty_evidence(self):
        for shape in [(160, 3), (100, 160)]:
            self.assertEqual(list(pantry_shape.propose(np.full(shape, 150, "u1"))), [])
