"""The reverse map refers to evidence in the input, never to rendered layers."""

import unittest
from hashlib import sha256

import numpy as np

from .residual import coverage, reverse_map, verify_photo


class ReverseTests(unittest.TestCase):
    def test_union_clipping_and_padding(self):
        s = {
            "size": [20, 20],
            "content_box": [0, 5, 20, 15],
            "entities": [
                {"evidence": {"box": [1.2, 3, 7.7, 8]}},
                {"evidence": {"box": [3, 7, 6, 8]}},
                {
                    "evidence": {
                        "segments": [[0, 12, 20, 12]],
                        "bands": [[0, 11, 5, 13], [12, 11, 20, 13]],
                    }
                },
            ],
        }
        m = reverse_map(s)
        self.assertFalse(m[:5].any())
        self.assertFalse(m[15:].any())
        self.assertTrue(m[12, 8])
        self.assertFalse(m[12, 2])
        self.assertEqual(coverage(s)["mapped"], 7 * 3 + 2 * (5 + 8))
        self.assertTrue(m[13:15].all())

    def test_source_has_priority_over_edited_geometry(self):
        s = {
            "size": [20, 20],
            "content_box": [0, 0, 20, 20],
            "entities": [
                {
                    "evidence": {"segments": [[3, 4, 3, 17], [10, 4, 10, 17]]},
                    "roots": ["a", "b"],
                }
            ],
        }
        first = reverse_map(s)
        s["entities"][0].update(roots=["a", "b", "c"], name="three lines")
        self.assertTrue(np.array_equal(first, reverse_map(s)))
        self.assertFalse(first[9, 3])
        self.assertTrue(first[9, 17])

    def test_no_observations_and_wrong_photo(self):
        rgb = np.zeros((20, 20, 3), "u1")
        s = {
            "size": [20, 20],
            "content_box": [0, 0, 20, 20],
            "entities": [],
            "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
        }
        verify_photo(rgb, s)
        self.assertTrue(reverse_map(s).all())
        with self.assertRaisesRegex(ValueError, "Photo differs"):
            verify_photo(255 - rgb, s)
