"""Drawing controls isolate the rim, radial strokes and hour spacing."""

import unittest

import cv2 as cv
import numpy as np

from .timepiece_shape import propose


def dial(rx=27, ry=31, center=(80, 55), marks=12, hands=(0, 120), dark=False, offset=0):
    image = np.full((110, 160), 54, "u1")
    cv.ellipse(image, center, (rx, ry), 0, 0, 360, 228, -1, cv.LINE_AA)

    def point(a, r):
        x = np.cos(np.deg2rad(a))
        y = np.sin(np.deg2rad(a))
        return np.rint(np.asarray(center) + np.array([x * rx, y * ry]) * r).astype("i")

    for i in range(marks):
        a = i * 360 / marks + offset * np.cos(2 * np.pi * i / marks)
        cv.line(image, point(a, 0.68), point(a, 0.86), 65, 2, cv.LINE_AA)
    for a in hands:
        cv.line(image, center, point(a, 0.58), 36, 2, cv.LINE_AA)
    return 255 - image if dark else image


class TimepieceShapeTest(unittest.TestCase):
    def test_hands_belong_to_face_and_follow_oblique_axes(self):
        for rx in (18, 27, 31):
            for dark in (True, False):
                with self.subTest(rx=rx, dark=dark):
                    [(_, parts)] = list(propose(dial(rx=rx, dark=dark)))
                    self.assertEqual(
                        [r[0] for r in parts],
                        ["clock", "clock_face", "clock_hand", "clock_hand"],
                    )
                    center = parts[1][1].mean(0)
                    np.testing.assert_allclose(center, [80.5, 55.5], atol=0.8)
                    tips = []
                    for name, hand, parent in parts[2:]:
                        self.assertEqual(parent, 1)
                        vec = (hand.mean(0) - center) / [rx, 31]
                        tips.append(np.degrees(np.arctan2(vec[1], vec[0])))
                    np.testing.assert_allclose(sorted(tips), [0, 120], atol=6)

    def test_wrong_pitch_or_missing_strokes(self):
        for case in [
            dial(marks=0),
            dial(marks=8),
            dial(hands=()),
            np.zeros((110, 160), "u1"),
        ]:
            self.assertEqual(list(propose(case)), [])

    def test_distinct_objects_and_no_duplicate_rims(self):
        gray = np.maximum(dial(center=(42, 55)), dial(center=(120, 55), rx=20))
        [left, right] = sorted(q[0][1][:, 0].mean() for _, q in propose(gray))
        np.testing.assert_allclose([left, right], [42.5, 120.5], atol=0.8)

    def test_neighbor_needs_its_own_strokes(self):
        # Model distorted hour spacing on the narrow side of a clock tower.
        front = dial(center=(42, 55))
        opts = {"center": (115, 55), "rx": 16, "offset": 12}
        side = dial(**opts, hands=(0, 125))
        self.assertEqual(list(propose(side)), [])
        pair = np.maximum(front, side)
        self.assertEqual(len(list(propose(pair))), 2)
        empty = np.maximum(front, dial(**opts, hands=()))
        [(_, parts)] = list(propose(empty))
        self.assertLess(parts[0][1][:, 0].mean(), 70)
