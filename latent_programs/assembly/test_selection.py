"""The mask must follow the intended parts even when their indices change."""

import unittest
from itertools import permutations

import numpy as np

from .local import FILE, Local
from .part_edit import render_parts
from .selection import expand, selected, transport
from .test_local import SHARED


class SelectionTest(unittest.TestCase):
    def test_all_permutations(self):
        ids = np.arange(5)
        for perm in permutations(range(5)):
            for word in range(1, 32):
                moved = transport(word, perm)
                np.testing.assert_array_equal(
                    selected(perm, moved), selected(ids, word)
                )

    def test_height_union(self):
        self.assertEqual(expand(np.arange(5), np.array([0, 0, 1, 0, 0]), 1), 27)
        # Keep the clicked piece even when most of it misses the band.
        self.assertTrue(
            expand(np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 1]), 2) & 1
        )

    def test_commands(self):
        with np.load(FILE) as w:
            model = Local(w)
        _, trace = render_parts(
            model, SHARED, True, [], None, shift=[0, -2, 0], pieces="11011"
        )
        self.assertEqual(trace["structure"]["selected"], [0, 1, 3, 4])
        self.assertEqual(trace["selected_points"], 515)
        self.assertEqual(trace["output_mask"], "11011")
        for word in ("00000", "bad", "22", "111111"):
            with self.assertRaises(ValueError):
                render_parts(model, SHARED, True, [], None, pieces=word)
        with self.assertRaises(ValueError):
            render_parts(model, SHARED, True, [], 1, pieces="00110")
