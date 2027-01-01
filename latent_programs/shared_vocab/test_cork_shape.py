"""A repeated shape still needs its own label, narrowing neck and base."""

import unittest

import cv2 as cv
import numpy as np

from .cork_shape import propose


def _scene(x=46, width=9, label=True, narrow=True, foot=True):
    canvas = np.full((114, 160), 155, "u1")
    edge = np.array([0.20, 0.20, 0.46, 0.46]) if narrow else np.full(4, 0.46)
    height = np.array([0, 0.83, 1.25, 3.8 if foot else 25])
    left = np.column_stack((-edge, height))
    right = np.column_stack((edge, height))
    polygon = np.vstack((left, right[::-1])) * width + [x, 7]
    cv.fillPoly(canvas, [np.rint(polygon * 16).astype("i4")], 24, shift=4)
    if label:
        low = round(x - 0.36 * width)
        high = round(x + 0.36 * width)
        canvas[7 + round(1.9 * width) : 7 + round(3.1 * width), low : high + 1] = 188
    return cv.GaussianBlur(canvas, (3, 3), 0.55)


class CorkTest(unittest.TestCase):
    def test_normalized_outline_with_measured_label(self):
        for width in (7, 9, 12, 16):
            with self.subTest(width=width):
                scene = _scene(width=width)
                ((score, parts),) = propose(scene)
                self.assertGreater(score, 0)
                self.assertEqual(
                    [name for name, _ in parts],
                    ["bottle", "bottle_neck", "bottle_label"],
                )
                for _, q in parts:
                    self.assertTrue(((0 <= q) & (q <= 1)).all())
                    self.assertGreater(cv.contourArea(q.astype("f")), 0)
                label = parts[2][1] * scene.shape[::-1]
                np.testing.assert_allclose(
                    label[[0, 1], 1],
                    7 + width * np.array([1.9, 3.1]),
                    atol=0.1 * width + 0.5,
                )

    def test_each_neighbor_needs_a_band(self):
        left = _scene(42)
        for label, centers in [(True, [42.5, 110.5]), (False, [42.5])]:
            pair = left.copy()
            pair[:, 80:] = _scene(110, label=label)[:, 80:]
            for src, expected in [
                (pair, centers),
                (pair[:, ::-1], 160 - np.array(centers)),
            ]:
                x = sorted(parts[0][1][:, 0].mean() * 160 for _, parts in propose(src))
                np.testing.assert_allclose(x, sorted(expected), atol=0.75)

    def test_blank_rail_and_missing_endpoints(self):
        for frame in (
            _scene(foot=False),
            _scene(narrow=False),
            _scene().T,
            np.zeros((114, 160), "u1"),
            np.ones((2, 2), "u1"),
        ):
            self.assertFalse(list(propose(frame)))


if __name__ == "__main__":
    unittest.main()
