"""Positive controls and ablations for the experimental remote detector."""

import unittest

import cv2 as cv
import numpy as np

from .remote_shape import propose


def _panel(case=True, buttons=4):
    image = np.full((128, 160), 215, np.uint8)
    if case:
        cv.rectangle(image, (60, 8), (100, 117), 50, -1)
    for center in [(80, 59), (80, 99), (70, 79), (90, 79)][:buttons]:
        cv.circle(image, center, 5, 155, -1)
    return image


def _keypad(period, contrast, length, two_axes=True):
    y, x = np.indices((110, 160))
    inside = (abs(x - 80) < length / 2) & (abs(y - 55) < 9)
    key_area = abs(x - 80 - length / 5) < length / 4
    strength = np.where(inside, np.where(key_area, 68, contrast), 0)
    pattern = np.cos(x * 2 * np.pi / period)
    if two_axes:
        pattern += np.cos(y * 2 * np.pi / period)
    return np.clip(130 + strength * pattern, 0, 255).astype(np.uint8)


class RemoteShapeTest(unittest.TestCase):
    def test_case_and_controls(self):
        for image in [_panel(), np.rot90(_panel()), 255 - _panel()]:
            ((_, parts),) = propose(image)
            self.assertEqual(
                [role for role, _ in parts], ["remote"] + ["remote_button"] * 4
            )
            for _, q in parts:
                self.assertEqual(q.shape, (4, 2))
                self.assertTrue(((q >= 0) & (q < image.shape[::-1])).all())

    def test_controls_need_casing_and_opposing_pairs(self):
        for image in [_panel(False), _panel(buttons=3), _panel(buttons=0)]:
            self.assertFalse(list(propose(image)))

    def test_repeated_grid_needs_both_axes(self):
        for params in [(4, 15, 66), (5, 30, 66), (6, 25, 80)]:
            ((_, parts),) = propose(_keypad(*params))
            self.assertEqual([role for role, _ in parts], ["remote", "remote_keypad"])
            self.assertFalse(list(propose(_keypad(*params, two_axes=False))))

    def test_parallel_controls_when_casing_joins_background(self):
        image = np.full((120, 160), 215, np.uint8)
        cv.rectangle(image, (61, 0), (99, 119), 50, -1)
        # Connected background prevents a closed outer contour.
        cv.rectangle(image, (94, 6), (159, 29), 50, -1)
        for x, y in [(80, 50), (80, 90), (70, 70), (90, 70)]:
            cv.rectangle(image, (x - 3, y - 8), (x + 3, y + 8), 155, -1)
        ((_, parts),) = propose(image)
        self.assertEqual(len(parts), 5)
        shell = parts[0][1]
        np.testing.assert_allclose(shell.min(axis=0), [61, 0], atol=2)
        np.testing.assert_allclose(shell.max(axis=0), [99, 119], atol=2)
