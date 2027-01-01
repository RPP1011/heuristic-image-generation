"""Controls for repeated fruit geometry, independent of the photo inventory."""

import unittest

import cv2 as cv
import numpy as np

from .produce_shape import correct, peaks, propose

PILE = [
    (38, 45, 14),
    (69, 41, 16),
    (97, 42, 11),
    (54, 73, 15),
    (83, 68, 12),
    (112, 74, 15),
]


def render(items=PILE, light=1, gloss=40):
    y, x = np.indices((120, 160))
    g = np.full_like(x, 54, dtype=float)
    for a, b, r in items:
        dx = (x - a) / r
        dy = (y - b) / r
        disk = dx * dx + dy * dy
        z = np.sqrt(np.maximum(0, 1 - disk))
        v = (
            90
            + light * (25 * dx - 32 * dy + 80 * z)
            + gloss * np.exp(-((dx - 0.22) ** 2 + (dy + 0.4) ** 2) * 20)
        )
        g[disk < 1] = v[disk < 1]
    return np.clip(g, 0, 255).astype("u1")


class ProduceShapeTest(unittest.TestCase):
    def test_locations_and_extents(self):
        original = render()
        for frame, mirror in (
            (original, False),
            (cv.flip(original, 1), True),
            (cv.GaussianBlur(original, (3, 3), 0.65), False),
            (render(light=0.8), False),
        ):
            with self.subTest(mirror=mirror):
                found = list(propose(frame))
                self.assertEqual(len(found), len(PILE))
                remaining = set(PILE)
                for score, parts in found:
                    self.assertGreater(score, 0)
                    ((role, polygon),) = parts
                    self.assertEqual(role, "orange")
                    self.assertEqual(polygon.shape, (12, 2))
                    self.assertTrue(np.all(polygon >= 0))
                    self.assertTrue(np.all(polygon <= frame.shape[::-1]))
                    u, v = polygon.mean(0)
                    if mirror:
                        u = frame.shape[1] - u
                    x, y, r = min(
                        remaining,
                        key=lambda row: np.hypot(u - row[0] - 0.5, v - row[1] - 0.5),
                    )
                    self.assertLess(np.hypot(u - x - 0.5, v - y - 0.5), 2.2)
                    self.assertAlmostEqual(np.ptp(polygon[:, 0]) * 0.5, r, delta=1.6)
                    remaining.remove((x, y, r))

    def test_wrong_arrangement(self):
        scattered = [
            (21, 22, 14),
            (69, 21, 16),
            (130, 22, 11),
            (20, 96, 15),
            (81, 95, 12),
            (132, 94, 15),
        ]
        for gray in (render(PILE[:1]), render(PILE[:3]), render(scattered)):
            # Center votes alone would accept the disconnected discs.
            self.assertGreater(len(peaks(gray)), 0)
            self.assertFalse(list(propose(gray)))

    def test_flat_discs_and_isolated_glints(self):
        for gray in (
            render(light=0, gloss=0),
            render(light=0),
            np.full((112, 160), 125, "u1"),
            np.zeros((8, 8), "u1"),
        ):
            self.assertFalse(list(propose(gray)))

    def test_boundary_correction(self):
        gray = render([(75, 58, 20)])
        x, y, r = correct(gray, 77, 56, 18)
        self.assertLess(np.hypot(x - 75, y - 58), np.hypot(2, 2))
        self.assertLess(abs(20 - r), 2)
