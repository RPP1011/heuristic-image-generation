"""Offset runs of measured spines and architectural counterexamples."""

import unittest

import cv2 as cv
import numpy as np

from . import stack_shape, volume_shape
from .test_volume_shape import stacks


def offset_rows(seed, count=2):
    rng = np.random.default_rng(seed)
    g = np.full((106, 160), 28, "u1")
    for j in range(count):
        x = 24 + j * 14
        bottom = 34 + 22 * j
        for k in range(22):
            width = rng.integers(1, 4)
            length = rng.integers(13, 17)
            top = bottom - length
            value = rng.integers(80, 114) if k % 2 else rng.integers(145, 190)
            g[top:bottom, x : x + width] = value + rng.integers(
                -10, 11, (length, width)
            )
            x += width
    return cv.GaussianBlur(g, (3, 3), 0.56)


class StackTests(unittest.TestCase):
    def test_measured_spines_follow_both_ends(self):
        for seed in (2, 3, 5, 6):
            img = offset_rows(seed)
            for g in [img, img[:, ::-1]]:
                with self.subTest(seed=seed):
                    found = list(stack_shape.propose(g))
                    self.assertGreaterEqual(len(found), 2)
                    seen = []
                    for score, parts in found:
                        [(role, v)] = parts
                        self.assertEqual(role, "book")
                        self.assertGreater(score, 0)
                        self.assertEqual(v.shape, (4, 2))
                        self.assertTrue((v >= 0).all() and (v <= g.shape[::-1]).all())
                        self.assertLessEqual(min(abs(v[2, 1] - b) for b in (34, 56)), 1)
                        self.assertLess(np.ptp(v[:, 0]), np.ptp(v[:, 1]) / 2)
                        self.assertTrue(
                            all(np.linalg.norm(v.mean(0) - u) > 1.5 for u in seen)
                        )
                        seen.append(v.mean(0))

    def test_missing_support_or_regular_grid(self):
        y, x = np.mgrid[:106, :160]
        windows = ((x % 6 < 3) & (y % 22 < 15)).astype("u1") * 170 + 25
        for g in (
            windows,
            offset_rows(3, 1),
            np.full_like(windows, 87),
            offset_rows(3).T,
        ):
            self.assertFalse(list(stack_shape.propose(g)))

    def test_repeated_openings_have_the_same_profile(self):
        g = offset_rows(5)
        g[36:57] = g[14:35]
        self.assertFalse(list(stack_shape.propose(g)))

    def test_shared_pass_keeps_the_previous_search_first(self):
        for g in (stacks(), offset_rows(3)):
            legacy = list(volume_shape.propose(g))
            new = list(stack_shape.propose(g))
            combined = list(stack_shape.combined(g))
            self.assertTrue(combined)
            self.assertEqual(len(combined), len(legacy) + len(new))
            for old, present in zip(legacy + new, combined):
                self.assertEqual(old[0], present[0])
                np.testing.assert_array_equal(old[1][0][1], present[1][0][1])
