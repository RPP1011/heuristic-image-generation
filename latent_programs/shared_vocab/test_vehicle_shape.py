"""Two visible faces, shared window rows and a separate base."""

import unittest

import cv2 as cv
import numpy as np

from .vehicle_shape import propose


def scene(ground=True, windows=True, two=True):
    g = np.full((120, 160), 176, "u1")
    g[85:, :] = 195
    top = (
        np.array([[34, 37], [91, 15], [128, 15]])
        if two
        else np.array([[28, 49], [91, 31], [135, 32]])
    )
    bottom = (
        np.array([[34, 90], [91, 97], [128, 98]])
        if two
        else np.array([[28, 90], [91, 97], [135, 98]])
    )

    def block(side, left, right, up, down, color):
        def xy(u, v):
            p = (1 - v) * top + v * bottom
            return p[side] * (1 - u) + p[side + 1] * u

        pts = [xy(left, up), xy(right, up), xy(right, down), xy(left, down)]
        cv.fillConvexPoly(g, np.rint(pts).astype("i"), color)

    for j in (0, 1):
        block(j, 0, 1, 0, 0.91, 248 - 198 * j)
        if ground:
            block(j, 0, 1, 0.9, 1, 14)
        if windows:
            for a, b in [(0.09, 0.27), (0.45, 0.69)] if two else [(0.14, 0.61)]:
                n = 5 if j == 0 else 2
                for k in range(n):
                    block(
                        j, (k + 0.14) / n, (k + 0.92) / n, a, b, 55 if j == 0 else 205
                    )
    return cv.GaussianBlur(g, (3, 3), 0.75)


class VehicleShape(unittest.TestCase):
    def test_projected_faces(self):
        for two in (False, True):
            original = scene(two=two)
            for g in (original, original[:, ::-1].copy()):
                [(score, parts)] = propose(g)
                self.assertTrue(0.7 < score <= 1)
                self.assertEqual(
                    [name for name, _ in parts],
                    ["bus"] + ["bus_window"] * (4 if two else 2),
                )
                hull = parts[0][1]
                self.assertEqual(hull.shape, (6, 2))
                np.testing.assert_allclose(hull[:, 1].min(), 15 if two else 31, atol=4)
                np.testing.assert_allclose(hull[:, 1].max(), 98, atol=4)
                for _, q in parts[1:]:
                    self.assertEqual(q.shape, (4, 2))
                    for point in q:
                        self.assertGreaterEqual(
                            cv.pointPolygonTest(hull.astype("f"), tuple(point), False),
                            0,
                        )
                if two:
                    self.assertLess(parts[1][1][:, 1].mean(), parts[3][1][:, 1].mean())

    def test_no_ground_contact(self):
        self.assertFalse(list(propose(scene(ground=False))))

    def test_unbroken_walls(self):
        self.assertFalse(list(propose(scene(windows=False))))

    def test_frontal_grid(self):
        g = np.full((120, 160), 180, "u1")
        g[20:95, 32:120] = 238
        g[94:101, 32:120] = 19
        for y in [27, 61]:
            for x in [35, 56, 77, 98]:
                g[y : y + 22, x : x + 17] = 37
        self.assertFalse(list(propose(g)))

    def test_flat_field(self):
        self.assertFalse(list(propose(np.full((160, 101), 120, "u1"))))
