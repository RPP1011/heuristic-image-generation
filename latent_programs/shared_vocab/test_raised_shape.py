"""Independent controls for contact and annular continuity in a gray frame."""

import unittest

import cv2 as cv
import numpy as np

from . import basin_shape, raised_shape


def ellipse(x, y, a, b):
    t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    return np.column_stack((x + a * np.cos(t), y + b * np.sin(t))).astype("f")


def seat():
    gray = np.full((146, 135), 52, "u1")
    cv.ellipse(gray, (65, 53), (26, 28), 0, 0, 360, 168, -1)
    cv.ellipse(gray, (65, 96), (27, 15), 0, 0, 360, 190, -1)
    cv.rectangle(gray, (57, 78), (73, 84), 180, -1)
    cv.ellipse(gray, (65, 96), (18, 10), 0, 0, 360, 38, -1)
    lid = ellipse(65, 53, 26, 28)
    rim = ellipse(65, 96, 27, 15)
    hole = ellipse(65, 96, 18, 10)
    hull = cv.convexHull(np.vstack([lid, rim]))[:, 0]
    return gray, [
        ("toilet", hull),
        ("toilet_lid", lid),
        ("toilet_rim", rim),
        ("toilet_opening", hole),
    ]


class RaisedTest(unittest.TestCase):
    def test_real_proposals_are_compatible(self):
        gray, _ = seat()
        for image in [gray, gray[:, ::-1], gray - 25]:
            candidates = [
                parts
                for _, parts in basin_shape.propose(image)
                if "toilet_rim" in dict(parts) and basin_shape.verify(image, parts)
            ]
            self.assertTrue(candidates)
            self.assertTrue(
                any(raised_shape.verified(image, parts) for parts in candidates)
            )

    def test_hinge_requires_contact(self):
        gray, parts = seat()
        self.assertTrue(raised_shape.verified(gray, parts))
        gray[79:82, :] = 35
        self.assertFalse(raised_shape.verified(gray, parts))
        self.assertIsNotNone(
            raised_shape.rim_evidence(gray.astype("f"), dict(parts)["toilet_opening"])
        )

    def test_aperture_and_lip_must_be_coherent(self):
        gray, parts = seat()
        flat = gray.copy()
        cv.ellipse(flat, (65, 96), (18, 10), 0, 0, 360, 190, -1)
        self.assertFalse(raised_shape.verified(flat, parts))
        # Break up the outer seat, preserving the inner aperture and hinge.
        y, x = np.indices(gray.shape)
        radius = np.hypot((x - 65) / 18, (y - 96) / 10)
        checker = (np.arange(135) // 4) % 2
        gray[(radius > 1.1) & (y > 82) & (checker == 1)] = 30
        self.assertFalse(raised_shape.verified(gray, parts))

    def test_frontal_view_requires_narrowing(self):
        gray = np.full((150, 120), 42, "u1")
        parts = [
            ("toilet", ellipse(60, 74, 27, 63)),
            ("toilet_lid", ellipse(60, 37, 26, 27)),
            ("toilet_opening", ellipse(60, 84, 14, 13)),
            ("toilet_base", ellipse(60, 119, 10, 16)),
        ]
        cv.ellipse(gray, (60, 37), (26, 27), 0, 0, 360, 170, -1)
        cv.ellipse(gray, (60, 84), (28, 23), 0, 0, 360, 160, -1)
        cv.rectangle(gray, (49, 102), (71, 135), 150, -1)
        self.assertTrue(raised_shape.verified(gray, parts))
        cv.rectangle(gray, (32, 102), (88, 135), 150, -1)
        self.assertFalse(raised_shape.verified(gray, parts))
