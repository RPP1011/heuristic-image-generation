"""Counterfactual geometry controls for the headboard and bedding rule."""

import unittest

import cv2 as cv
import numpy as np

from .bed_shape import _footboard, propose


def _example(w=90, curve=4, post=True, fold=True, rail=35):
    pillow = 168
    g = np.full((140, 160), 148, "u1")
    left = 80 - w // 2
    right = left + w
    cv.rectangle(g, (left, rail), (right, rail + 35), 45, -1)
    cv.rectangle(g, (left + 2, rail + 1), (right - 3, rail + 4), 62, -1)
    if not post:
        g[rail : rail + 36] = 45
    if not curve:
        xy = np.array(
            [
                (left, rail + 16),
                (right, rail + 16),
                (right + 17, rail + 68),
                (left - 17, rail + 68),
            ]
        )
    else:
        xy = [
            (x, round(rail + 16 - curve * np.sin(2 * np.pi * (x - left) / w) ** 2))
            for x in range(left, right + 1)
        ] + [(right + 17, rail + 68), (left - 17, rail + 68)]
    cv.fillPoly(g, [np.array(xy)], pillow)
    if fold:
        cv.line(g, (80, rail + 15), (81, rail + 32), 87, 3)
        cv.line(g, (left - 3, rail + 31), (right + 3, rail + 32), 135, 2)
    cv.rectangle(g, (left - 17, rail + 68), (right + 17, rail + 82), 57, -1)
    return cv.GaussianBlur(g, (3, 3), 0.7)


class BedTest(unittest.TestCase):
    def test_crest_and_seam_have_distinct_roles(self):
        for width in (84, 92, 100):
            g = _example(w=width)
            for image in (g, cv.flip(g, 1)):
                ((_, parts),) = propose(image)
                self.assertEqual(
                    [r for r, _ in parts], ["bed", "headboard", "pillow", "pillow"]
                )
                self.assertLess(parts[2][1][:, 0].max(), parts[3][1][:, 0].min())
                self.assertAlmostEqual(np.ptp(parts[1][1][:, 0]), width, delta=5)
                for _, outline in parts:
                    self.assertTrue(3 <= len(outline) <= 12)
                    self.assertTrue(
                        np.all((outline >= 0) & (outline <= image.shape[1::-1]))
                    )
                    self.assertGreater(cv.contourArea(outline.astype("f")), 5)
            ((_, single),) = propose(_example(w=width, fold=False))
            self.assertEqual([r for r, _ in single], ["bed", "headboard"])

    def test_rail_moves_the_attached_crest(self):
        ((_, a),) = propose(_example(rail=35))
        ((_, b),) = propose(_example(rail=46))
        for (role, left), (other, right) in zip(a, b, strict=True):
            self.assertEqual(role, other)
            self.assertAlmostEqual(right[:, 1].min() - left[:, 1].min(), 11, delta=2)

    def test_require_post_and_nonrigid_crest(self):
        for g in (
            _example(post=False),
            _example(fold=False, curve=0),
            np.zeros((120, 160), "u1"),
            np.ones((22, 72), "u1"),
        ):
            self.assertEqual(list(propose(g)), [])

    def test_footboard_needs_a_second_boundary(self):
        g = np.full((120, 160), 200, "u1")
        q = np.array([[50, 28], [109, 28], [130, 73], [28, 73]], float)
        self.assertIsNone(_footboard(g, q))
        g[73:] = 55
        self.assertIsNone(_footboard(g, q))
        g[95:] = 130
        board = _footboard(g, q)
        self.assertIsNotNone(board)
        self.assertEqual(board[:, 1].max(), 95)
