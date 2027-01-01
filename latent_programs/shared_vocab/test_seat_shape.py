"""Structural controls for the independent slatted chair proposal."""

import unittest

import cv2
import numpy as np

from .seat_shape import propose


def slats(legs=True):
    gray = np.full((106, 160), 208, "u1")
    cv2.rectangle(gray, (35, 18), (80, 29), 47, -1)
    for x in [44, 52, 60, 68]:
        cv2.rectangle(gray, (x - 1, 29), (x + 1, 58), 47, -1)
    cv2.rectangle(gray, (35, 57), (90, 62), 47, -1)
    if legs:
        for x, lean in [(42, -7), (63, 0), (85, 5)]:
            cv2.line(gray, (x, 60), (x + lean, 99), 47, 3)
    return gray


class SeatShape(unittest.TestCase):
    def test_empty_chair(self):
        gray = slats()
        for frame in [gray, 255 - gray, gray[:, ::-1], 255 - gray[:, ::-1]]:
            [(score, parts)] = propose(frame)
            self.assertGreater(score, 0.8)
            self.assertEqual(parts[0][0], "chair")
            self.assertEqual(sum(role == "chair_slat" for role, _ in parts), 4)
            self.assertGreaterEqual(sum(role == "chair_leg" for role, _ in parts), 2)
            for _, poly in parts:
                self.assertTrue(3 <= len(poly) <= 12)
                self.assertTrue(np.all(poly >= 0))
                self.assertTrue(np.all(poly <= gray.shape[1::-1]))

    def test_parallel_grille(self):
        self.assertFalse(list(propose(slats(legs=False))))
        stripes = np.tile(np.arange(160, dtype="u1") % 8 < 3, (120, 1))
        self.assertFalse(list(propose(np.where(stripes, 200, 20).astype("u1"))))
