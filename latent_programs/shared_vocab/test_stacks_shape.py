"""Evidence controls for individual volumes in a row or a pile."""

import unittest

import numpy as np

from . import stacks_shape as stacks


class StackTests(unittest.TestCase):
    def test_blank(self):
        g = np.full((104, 160), 95, np.uint8)
        self.assertFalse(stacks.detect(g))
        self.assertFalse(stacks.detect(g, np.repeat(g[:, :, None], 3, axis=2)))

    def test_grating_has_no_shared_ends(self):
        g = np.full((96, 160), 120, np.uint8)
        rgb = np.repeat(g[:, :, None], 3, axis=2)
        rng = np.random.default_rng(21)
        for x in range(0, 160, 4):
            rgb[:, x : x + 4] = rng.integers(0, 255, 3)
        self.assertFalse(stacks.detect(g, rgb))
        self.assertFalse(stacks.detect(g.T, rgb.transpose(1, 0, 2)))

    def test_missing_separator_does_not_invent_a_book(self):
        # Work on the transposed pile, after locating the common span.
        rgb = np.full((120, 100, 3), 20, np.uint8)
        t = 36
        for j in range(6):
            rgb[t:78, 22 + j * 8 : 30 + j * 8] = (
                (180, 55, 40) if j % 2 else (45, 187, 224)
            )

        def proposed():
            return stacks.horizontal(stacks.features(rgb), (8, 46, 57, 39))

        books = proposed()
        self.assertEqual(len(books), 6)
        for score, labels, _, info in books:
            self.assertTrue(info["horizontal_stack"])
            self.assertGreater(score, 0)
            role, q = labels[0]
            self.assertEqual(role, "book")
            self.assertTrue(np.all((q >= 0) & (q <= 1)))
            self.assertGreater(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
        rgb[:, 38:46] = rgb[:, 30:38]
        self.assertLess(len(proposed()), 6)
