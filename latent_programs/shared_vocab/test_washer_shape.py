"""Test which measured boundaries support a front-loading machine."""

import unittest

import cv2
import numpy as np

from .washer_shape import propose


def sample(radius=14, *, cabinet=True, rim=True, window=True, center=(80, 68)):
    x, y = center
    a = np.full((128, 160), 24 if cabinet else 201, "u1")
    if cabinet:
        cv2.rectangle(
            a,
            (x - 2 * radius, y - 3 * radius),
            (x + 2 * radius, y + 2 * radius),
            201,
            -1,
        )
    if rim:
        cv2.circle(a, center, round(1.44 * radius), 165, 2, cv2.LINE_AA)
    if window:
        cv2.circle(a, center, radius, 45, -1, cv2.LINE_AA)
    return a


class WasherShapeTest(unittest.TestCase):
    def test_window_is_a_child_of_the_door(self):
        for radius in [9, 14, 20]:
            ((_, parts),) = propose(sample(radius))
            body, door, glass = parts
            self.assertEqual(
                [body[0], door[0], glass[0]],
                ["washing_machine", "washing_machine_door", "washing_machine_window"],
            )
            self.assertEqual(glass[2], 1)
            self.assertGreater(np.ptp(door[1][:, 0]), np.ptp(glass[1][:, 0]))
            np.testing.assert_allclose(door[1].mean(0), glass[1].mean(0), atol=0.5)

    def test_requires_seam_glass_and_panel(self):
        for missing in ["rim", "window", "cabinet"]:
            self.assertFalse(list(propose(sample(**{missing: False}))))
        self.assertFalse(list(propose(np.full((90, 160), 80, "u1"))))

    def test_space_for_controls_above_the_door(self):
        self.assertFalse(list(propose(cv2.rotate(sample(), cv2.ROTATE_180))))

    def test_two_appliances_remain_separate(self):
        a = np.maximum(sample(center=(39, 65)), sample(center=(120, 65)))
        results = list(propose(a))
        self.assertEqual(len(results), 2)
        centers = sorted([float(parts[-1][1].mean(0)[0]) for _, parts in results])
        np.testing.assert_allclose(centers, [39.5, 120.5], atol=1)
