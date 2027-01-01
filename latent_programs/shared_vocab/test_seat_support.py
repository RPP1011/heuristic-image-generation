"""Geometric controls for the seat and paired foot experiment."""

import unittest

import cv2
import numpy as np

from .seat_support import propose


def frame(back=True, feet=True):
    gray = np.full((130, 160), 214, "u1")
    if back:
        cv2.rectangle(gray, (47, 19), (92, 65), 116, -1)
    cv2.rectangle(gray, (45, 65), (94, 70), 35, -1)
    for x in (48, 91):
        cv2.rectangle(gray, (x - 2, 70), (x + 2, 111 if feet else 129), 35, -1)
    return gray


class PairedFeet(unittest.TestCase):
    def test_panel(self):
        for gray in (frame(), 255 - frame()):
            out = list(propose(gray))
            self.assertTrue(out)
            self.assertEqual(
                [role for role, _ in out[0][1]],
                ["chair", "chair_back", "chair_leg", "chair_leg"],
            )

    def test_table(self):
        self.assertFalse(list(propose(frame(back=False))))

    def test_missing_floor(self):
        self.assertFalse(list(propose(frame(feet=False))))
