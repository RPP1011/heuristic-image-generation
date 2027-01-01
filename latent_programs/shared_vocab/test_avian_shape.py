"""Shape controls for lateral birds, their attached bills and leg evidence."""

import unittest

import cv2 as cv
import numpy as np

from .avian_shape import _underside, propose


def wader(legs=True, beak=True, background=150):
    g = np.full((118, 160), background, np.uint8)
    if legs:
        cv.line(g, (84, 64), (85, 90), 30, 2)
        cv.line(g, (95, 65), (97, 91), 30, 2)
    if beak:
        cv.line(g, (60, 40), (37, 56), 30, 2)
    cv.ellipse(g, (88, 55), (26, 13), 14, 0, 360, 60, -1)
    cv.circle(g, (63, 39), 8, 60, -1)
    cv.line(g, (63, 39), (76, 51), 60, 11)
    cv.fillPoly(g, [np.array([[96, 53], [132, 60], [93, 67]], "i4")], 60)
    return g


class AvianTest(unittest.TestCase):
    def test_parts(self):
        ((_, parts),) = list(propose(wader()))
        self.assertEqual(
            [part[0] for part in parts],
            ["bird", "bird_head", "bird_beak", "bird_leg", "bird_leg"],
        )
        self.assertEqual(parts[2][2], 1)
        np.testing.assert_allclose(parts[1][1].mean(0), [63, 39], atol=3)
        self.assertLess(parts[2][1][:, 0].min(), 40)
        legs = sorted(q.mean(0)[0] for _, q in parts[3:])
        np.testing.assert_allclose(legs, [85, 96], atol=2)
        for p in parts:
            self.assertLessEqual(len(p[1]), 12)
            self.assertGreater(cv.contourArea(p[1].astype("f")), 0)

    def test_underside_requires_two_edges(self):
        # An adjacent flat field with no lower boundary is insufficient.
        top = np.array([[26, 22], [89, 22], [89, 41], [26, 41]], float) + 0.5
        g = np.full((90, 120), 118, np.uint8)
        g[22:42, 26:90] = 50
        self.assertIsNone(_underside(g, top))
        g[42:, 33:82] = 211
        self.assertIsNone(_underside(g, top))
        g[50:, 33:82] = 118
        for src in (g, 255 - g):
            expanded = _underside(src, top)
            self.assertIsNotNone(expanded)
            self.assertAlmostEqual(expanded[:, 1].max(), 49.5, delta=1)
            self.assertEqual(expanded[:, 1].min(), 22.5)
        self.assertIsNone(_underside(g[:51], top))

    def test_absent_legs_not_invented(self):
        ((_, parts),) = list(propose(wader(legs=False)))
        self.assertEqual([p[0] for p in parts], ["bird", "bird_head", "bird_beak"])

    def test_crown_and_feet_alone_are_insufficient(self):
        self.assertFalse(list(propose(wader(beak=False))))
        self.assertFalse(list(propose(cv.flip(wader(), 0))))
        self.assertFalse(list(propose(np.zeros((112, 160), "u1"))))

    def test_reflection_and_exposure(self):
        def centroid(polygon):
            # Contour simplification can change the vertex count on reflection.
            m = cv.moments(polygon.astype("f"))
            return np.array([m["m10"], m["m01"]]) / m["m00"]

        for background in (130, 180, 220):
            g = wader(background=background)
            ((_, a),) = list(propose(g))
            ((_, b),) = list(propose(cv.flip(g, 1)))
            self.assertEqual([p[0] for p in a], [p[0] for p in b])
            for left, right in zip(a, b, strict=True):
                expected = centroid(left[1])
                expected[0] = g.shape[1] - expected[0]
                np.testing.assert_allclose(centroid(right[1]), expected, atol=1.0)
