"""Evidence controls for repeated coated and powdered pastry groups."""

import unittest

import cv2 as cv
import numpy as np

from . import baking_shape as baking


class BakingTest(unittest.TestCase):
    def test_empty(self):
        blank = np.full((100, 160), 114, np.uint8)
        self.assertEqual([], baking.detect(blank))
        self.assertEqual(
            [], baking.detect(blank, cv.cvtColor(blank, cv.COLOR_GRAY2RGB))
        )

    def test_appearance_needs_repetition_and_separate_edges(self):
        # A broad, pale coating, then a warmer transition and returning rim.
        a = [25, 28, 9, 7, 127, 12, 36, 60, 110, 1, 1, 66, 90, 102, 0.45, 28]
        z = np.array([a, a], float)
        self.assertFalse(list(baking.select(z)))
        z[1, 0] += 19
        self.assertEqual(len(list(baking.select(z))), 2)
        # A bright panel with no return beyond the edge cannot support the pair.
        z[1, -1] = 0
        self.assertFalse(list(baking.select(z)))
        z[1, -1] = 28
        z[1, 0] += 40
        self.assertFalse(list(baking.select(z)))

    def test_powdered_chain_needs_mutual_support(self):
        disc = [25, 28, 12, 10, 180, 12, 5, 110, 55, 1, 0, 66, 90, 102, 0, 0]
        row = np.tile(np.array(disc, float), (4, 1))
        row[:, 0] += np.arange(4) * 24
        # The middle two each see four discs but the endpoints see only three.
        self.assertFalse(list(baking.select(row)))
        row[2:, 0] -= 48
        row[2:, 1] += 24
        self.assertEqual(len(list(baking.select(row))), 4)

    def test_powdered_cluster(self):
        rgb = np.full((115, 160, 3), 38, np.uint8)
        for x, y in [(54, 42), (88, 42), (54, 70), (88, 70)]:
            cv.ellipse(rgb, (x, y), (14, 10), 0, 0, 360, (206, 193, 182), -1)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        proposals = baking.detect(gray, rgb)
        self.assertEqual(len(proposals), 4)
        for _, parts, _, meta in proposals:
            role, outline = parts[0]
            self.assertEqual(role, "donut")
            self.assertEqual(meta["group_size"], 4)
            self.assertEqual(outline.shape, (12, 2))
            self.assertTrue(np.all((outline >= 0) & (outline <= 1)))
