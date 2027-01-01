"""Require visible individual boundaries even inside otherwise convincing shelving."""

import unittest

import cv2 as cv
import numpy as np

from .volume_shape import RULE, detect, propose


def stacks():
    g = np.full((90, 120), 28, "u1")
    rng = np.random.default_rng(4)
    for base in [32, 52]:
        x = 22
        for i in range(17):
            width = rng.integers(2, 4)
            top = base - rng.integers(10, 14)
            ink = rng.integers(75, 102) if i % 2 else rng.integers(140, 176)
            g[top:base, x : x + width] = ink + rng.integers(-9, 10, (base - top, width))
            x += width
        g[base : base + 2, 20:70] = 155
    return g


class VolumeTest(unittest.TestCase):
    def test_distinct_volumes(self):
        g = stacks()
        for shift in (-8, 19):
            rows = list(propose(np.roll(g, shift, axis=1)))
            self.assertGreaterEqual(len(rows), 4)
            for _, family in rows:
                self.assertEqual(len(family), 1)
                role, q = family[0]
                self.assertEqual(role, "book")
                a, b = np.rint(q[[0, 2]]).astype(int) - [shift, 0]
                x, y = a
                u, v = b
                self.assertIn(v, (32, 52))
                self.assertTrue(2 <= u - x <= 3)
                self.assertGreater(g[y, x:u].mean() - g[y - 1, x:u].mean(), 32)

    def test_no_inferred_books_without_seams(self):
        g = stacks()
        g[:, 48:56] = 28
        self.assertTrue(list(propose(g)))
        for _, family in propose(g):
            _, q = family[0]
            self.assertTrue(q[:, 0].max() <= 48.5 or q[:, 0].min() >= 55.5)

    def test_no_book_from_shelf_alone(self):
        g = stacks()
        g[:] = g.mean(1, keepdims=True)
        self.assertFalse(list(propose(g)))

    def test_repeated_rails_are_not_books(self):
        g = stacks()
        for y in (32, 52):
            columns = np.arange(60) % 4
            g[y - 13 : y, 20:80] = np.where(columns < 2, 154, 71)
            g[y - 12 : y : 2, 20:80] += 7
        self.assertFalse(list(propose(g)))


def synthetic(seed, n=3):
    rng = np.random.default_rng(seed)
    frame = np.full((108, 134, 3), 28, "u1")
    labels = []
    for row in range(n):
        base = 32 + row * 27
        left = 14
        while left < 112:
            width = rng.integers(2, 6)
            height = rng.integers(17, 22)
            paint = rng.integers(60, 205) + rng.integers(-38, 39, 3)
            fill = paint + rng.integers(-9, 10, (height, width, 1))
            frame[base - height : base, left : left + width] = np.clip(fill, 0, 255)
            labels.append([left, base - height, left + width, base])
            left += width
        frame[base : base + 3, 10:122] = 139
    # Vary apparent widths and texture by area sampling the painted volumes.
    return cv.resize(
        frame, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA
    ), np.array(labels) * 0.5


def scan(image):
    return detect(cv.cvtColor(image, cv.COLOR_RGB2GRAY), image)


class ShelfPairs(unittest.TestCase):
    def test_irregular_spines_have_local_support(self):
        for seed in (0, 1, 2, 3):
            rgb, truth = synthetic(seed)
            found = scan(rgb)
            self.assertGreaterEqual(len(found), 4)
            matched = set()
            for _, parts, rule, details in found:
                self.assertEqual(rule, RULE)
                ((role, outline),) = parts
                self.assertEqual(role, "book")
                self.assertGreater(details["flank_support"], 0.55)
                self.assertTrue(np.all((outline >= 0) & (outline <= 1)))
                left, right = (outline * rgb.shape[1::-1])[[0, 2]]
                overlap = np.maximum(
                    0, np.minimum(right, truth[:, 2:]) - np.maximum(left, truth[:, :2])
                ).prod(1)
                union = (
                    np.prod(right - left)
                    + np.prod(truth[:, 2:] - truth[:, :2], axis=1)
                    - overlap
                )
                best = np.argmax(overlap / union)
                if overlap[best] / union[best] > 0.5:
                    matched.add(best)
            self.assertGreaterEqual(len(matched), 3)
            self.assertGreaterEqual(len(scan(cv.flip(rgb, 1))), 4)

    def test_earlier_grayscale_path_remains_independent(self):
        rgb, _ = synthetic(0)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        self.assertFalse(detect(gray))
        self.assertFalse(detect(gray, np.repeat(gray[:, :, None], 3, axis=2)))
        self.assertFalse(detect(gray[:8], rgb[:8]))

    def test_requires_other_rows_and_individual_boundaries(self):
        for seed in range(4):
            rgb, _ = synthetic(seed, 1)
            self.assertFalse(scan(rgb))
            full, _ = synthetic(seed)
            uniform = np.repeat(
                full.mean(1, keepdims=True).astype("u1"), full.shape[1], axis=1
            )
            self.assertFalse(scan(uniform))
            rails = np.tile(full[:, 14:18], (1, 15, 1))
            self.assertFalse(scan(rails))
