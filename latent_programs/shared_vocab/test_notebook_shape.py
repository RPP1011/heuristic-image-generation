"""Synthetic geometry and ablations for the notebook detector."""

import unittest

import cv2 as cv
import numpy as np

from .notebook_shape import propose


def scene(device="hinged", keys=True):
    gray = np.full((120, 160), 110, "u1")
    cv.rectangle(gray, (44, 10), (115, 61), 25, -1)
    cv.rectangle(gray, (48, 14), (111, 56), 220, -1)
    cv.rectangle(gray, (57, 21), (74, 35), 150, -1)
    cv.line(gray, (56, 39), (106, 39), 73, 3)
    if device == "hinged":
        outline = np.array([[44, 61], [115, 61], [124, 98], [35, 98]])
        cv.fillConvexPoly(gray, outline, 40)
        if keys:
            for y in range(65, 84, 4):
                for x in range(49, 113, 5):
                    cv.rectangle(gray, (x, y), (x + 2, y + 1), 150, -1)
    elif device == "monitor":
        cv.rectangle(gray, (76, 61), (83, 90), 40, -1)
        cv.rectangle(gray, (63, 89), (97, 93), 40, -1)
    elif device == "cabinet":
        cv.rectangle(gray, (44, 61), (115, 98), 40, -1)
    return gray


class NotebookTest(unittest.TestCase):
    def test_screen_needs_a_projecting_deck(self):
        for kind in ("monitor", "cabinet", "screen"):
            self.assertFalse(list(propose(scene(kind))))

    def test_key_region_requires_its_own_evidence(self):
        ((_, parts),) = propose(scene(keys=False))
        self.assertEqual([name for name, _ in parts], ["laptop", "display"])

    def test_appearance_and_tilt(self):
        view = scene()
        tilted = cv.warpAffine(
            view, cv.getRotationMatrix2D((80, 60), 10, 1), (160, 120), borderValue=110
        )
        for image in (view, tilted, 255 - view, view // 2):
            ((_, parts),) = propose(image)
            self.assertEqual(
                [role for role, _ in parts], ["laptop", "display", "laptop_keyboard"]
            )
            self.assertLess(parts[1][1][:, 1].max(), parts[2][1][:, 1].min() + 10)
            for _, polygon in parts:
                self.assertTrue(np.isfinite(polygon).all())

    def test_two_displays_with_separate_decks(self):
        image = np.hstack([scene(), scene(keys=False)])
        detections = sorted(propose(image), key=lambda d: d[1][0][1][:, 0].mean())
        self.assertEqual([len(parts) for _, parts in detections], [3, 2])
        self.assertLess(detections[0][1][0][1][:, 0].max(), 160)
        self.assertGreater(detections[1][1][0][1][:, 0].min(), 160)
