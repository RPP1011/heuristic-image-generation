"""Ablations of the casing, display, supports and competing deck."""

import unittest

import cv2 as cv
import numpy as np

from .display_shape import propose
from .test_notebook_shape import scene


class DisplayTest(unittest.TestCase):
    def test_support_and_image(self):
        for device in ("monitor", "screen", "cabinet", "hinged"):
            view = scene(device)
            for dark in (False, True):
                if dark:
                    view[14:57, 48:112] = 45
                with self.subTest(device=device, dark=dark):
                    self.assertEqual(len(list(propose(view))), int(device == "monitor"))

    def test_divided_window_and_blank_panel(self):
        view = scene("monitor")
        view[14:57, 48:112] = 225
        self.assertFalse(list(propose(view)))
        view[14:57, 79:82] = 30
        self.assertFalse(list(propose(view)))

    def test_case_contains_screen_after_camera_changes(self):
        view = scene("monitor")
        tilted = cv.warpAffine(
            view, cv.getRotationMatrix2D((80, 60), 12, 1), (160, 120), borderValue=110
        )
        for gray in (
            view,
            tilted,
            cv.flip(view, 1),
            cv.GaussianBlur(view, (3, 3), 0.65),
        ):
            ((score, parts),) = propose(gray)
            self.assertGreater(score, 0)
            self.assertEqual([name for name, _ in parts], ["tv", "display"])
            outer, inner = (q.astype("f") for _, q in parts)
            self.assertTrue(np.all(outer >= 0))
            self.assertTrue(np.all(outer <= gray.shape[::-1]))
            for pt in inner:
                self.assertGreater(cv.pointPolygonTest(outer, tuple(pt), True), 0)
            self.assertGreater(cv.contourArea(inner), 0.55 * cv.contourArea(outer))

    def test_neighboring_screens_keep_separate_supports(self):
        monitor = scene("monitor")[:, 28:132]
        both = np.hstack([monitor, monitor])
        self.assertEqual(len(list(propose(both))), 2)
        beside_laptop = np.hstack([scene("hinged")[:, 28:132], monitor])
        ((_, parts),) = propose(beside_laptop)
        self.assertGreater(parts[0][1][:, 0].min(), monitor.shape[1])
