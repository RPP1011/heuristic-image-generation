"""Independent counterfactuals for room fittings and their image evidence."""

import unittest

import cv2 as cv
import numpy as np

from . import fixture_shape as fixture


def roles(g):
    return [role for _, parts, _, _ in fixture.detect(g) for role, _ in parts]


class FixtureTests(unittest.TestCase):
    def test_aligned_frames_require_a_pair(self):
        g = np.full((106, 160), 115, np.uint8)
        cv.rectangle(g, (20, 14), (46, 31), 87, 2)
        self.assertEqual(roles(g), [])
        cv.rectangle(g, (20, 39), (46, 56), 87, 2)
        for scale in (1, 4):
            image = cv.resize(
                g, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST
            )
            self.assertEqual(roles(image), ["picture_frame"] * 2)

    def test_blinds_require_two_slopes(self):
        y, x = np.indices((106, 160))

        def panel(slope):
            return np.where(
                (x < 55) | (x > 91),
                150 + 55 * np.cos(2 * np.pi * (y - slope * np.abs(x - 75)) / 5.6),
                100,
            ).astype("u1")

        self.assertEqual(roles(panel(0)), [])
        image = panel(0.12)
        self.assertEqual(roles(image), ["window_blinds"] * 2)
        image[:, :80] = 100
        self.assertEqual(roles(image), [])

    def test_boards_require_a_side_and_spines_are_separate(self):
        g = np.full((96, 160), 60, "u1")
        for y in [8, 31, 54]:
            cv.line(g, (83, y), (128, y), 190, 2)
        self.assertEqual(roles(g), [])
        cv.line(g, (129, 8), (129, 54), 190, 2)
        self.assertEqual(roles(g), ["shelf"] * 3)
        boards = [
            fixture.rect(20, 8, 130, 10),
            fixture.rect(20, 31, 130, 33),
            fixture.rect(83, 54, 130, 56),
        ]
        self.assertFalse(list(fixture.case(g, boards)))
        g[16:28, 91:113:2] = 185
        self.assertFalse(list(fixture.case(g, boards)))
        g[39:51, 91:113:2] = 185
        self.assertEqual([r[1][0][0] for r in fixture.case(g, boards)], ["bookcase"])

    def test_window_alone_is_insufficient(self):
        g = np.full((96, 160), 37, np.uint8)
        g[9:53, 42:116] = 178
        q = fixture.rect(42, 9, 116, 53)
        self.assertEqual(list(fixture.trim(g, q)), [])
        g[9:53, 78:81] = 42
        g[55:60, 42:116] = 105
        for scale in (1, 4):
            size = np.array(g.shape[::-1]) * scale
            self.assertEqual(fixture.order([], size, g), [])
            rows = [({"role": "window", "form": "frame"}, q * scale, {})]
            extra = fixture.order(rows, size, g)
            self.assertCountEqual(
                [p.get("role") for p, _, _ in extra],
                ["window", "window_mullion", "window_sill"],
            )
            for _, poly, trace in extra[1:]:
                self.assertTrue(trace["uncertain"])
                self.assertTrue(np.all((0 <= poly) & (poly <= size)))
                self.assertAlmostEqual(poly[:, 0].mean() / scale, 79, delta=1)
            self.assertEqual(len(fixture.order(extra, size, g)), len(extra))

    def test_uniform_and_narrow(self):
        for shape in ((96, 160), (2, 80), (40, 640), (10, 640)):
            self.assertEqual(roles(np.zeros(shape, "u1")), [])
