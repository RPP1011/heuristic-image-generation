"""Shape and stroke controls with a different font from the detector's line drawings."""

import unittest

import cv2 as cv
import numpy as np

from .octagon_shape import propose


def synthetic(text="STOP", shape="octagon", angle=0, radius=49):
    g = np.full((128, 160), 130, "u1")
    xy = np.array([80, 64])
    for r, v in [(radius, 230), (radius - 3, 50)]:
        if shape == "octagon":
            p = np.arange(8) * np.pi / 4 + np.pi / 8
            q = np.c_[np.cos(p), np.sin(p)] * r / np.cos(np.pi / 8) + xy
            cv.fillPoly(g, [np.rint(q).astype("i4")], v)
        elif shape == "circle":
            cv.circle(g, tuple(map(int, xy)), r, v, -1)
        else:
            cv.rectangle(g, (80 - r, 64 - r), (80 + r, 64 + r), v, -1)
    if text:
        label = np.full((26, 85), 50, "u1")
        cv.putText(label, text, (2, 23), cv.FONT_HERSHEY_SIMPLEX, 1, 245, 3, cv.LINE_AA)
        w, h = int(0.83 * radius), int(0.35 * radius)
        g[64 - h : 64 + h, 80 - w : 80 + w] = cv.resize(label, (2 * w, 2 * h))
    return cv.warpAffine(
        g, cv.getRotationMatrix2D((80, 64), angle, 1), (160, 128), borderValue=130
    )


class SignTests(unittest.TestCase):
    def test_scale_and_baseline(self):
        for angle, radius in [(0, 49), (26, 49), (-14, 49), (10, 25), (0, 16)]:
            with self.subTest(angle=angle, radius=radius):
                ((score, parts),) = list(propose(synthetic(angle=angle, radius=radius)))
                ((role, outline),) = parts
                self.assertEqual(role, "stop_sign")
                self.assertEqual(outline.shape, (8, 2))
                self.assertGreater(score, 0.47)
                np.testing.assert_allclose(outline.mean(0), [80, 64], atol=3)

    def test_lookalike_words(self):
        for text in ["", "SLOW", "POST"]:
            self.assertEqual(list(propose(synthetic(text))), [])

    def test_requires_eight_flat_sides(self):
        for shape in ["circle", "square"]:
            self.assertEqual(list(propose(synthetic(shape=shape))), [])

    def test_two_translated_signs_keep_separate_detections(self):
        g = synthetic(radius=19)

        def shift(x):
            return cv.warpAffine(
                g, np.float32([[1, 0, x], [0, 1, 16]]), (160, 128), borderValue=130
            )

        pair = shift(-42)
        pair[:, 80:] = shift(42)[:, 80:]
        centers = sorted(parts[0][1].mean(0).tolist() for _, parts in propose(pair))
        np.testing.assert_allclose(centers, [[38, 80], [122, 80]], atol=2)
