"""Tests for the geometry of a telescoping handle and its supporting case."""

import unittest

import cv2 as cv
import numpy as np

from .baggage_shape import propose


def example(spacing=8, tilt=0, omit=None):
    gray = np.full((160, 110), 202, "u1")
    x = 54
    top = 39
    bottom = top + 3 * spacing
    half = spacing // 2
    for k in [-1, 1]:
        if omit != "rail" or k > 0:
            cv.line(gray, (x + k * half, top), (x + k * half, bottom), 25, 1)
    if omit != "grip":
        cv.rectangle(gray, (x - half - 1, top - 2), (x + half + 1, top), 28, -1)
    if omit != "case":
        cv.rectangle(
            gray, (x - 3 * half, bottom), (x + 3 * half, bottom + 5 * spacing), 53, -1
        )
    if tilt:
        gray = cv.warpAffine(
            gray,
            np.array([[1.0, tilt, -80 * tilt], [0.0, 1.0, 0.0]]),
            (110, 160),
            borderMode=cv.BORDER_REPLICATE,
        )
    return gray


class TestBaggage(unittest.TestCase):
    def test_family_and_opening(self):
        for gray in (example(4), example(10), 255 - example(8), example(8, 0.15)):
            found = list(propose(gray))
            self.assertEqual(len(found), 1)
            score, family = found[0]
            self.assertGreater(score, 0)
            self.assertEqual(
                [role for role, _ in family],
                ["suitcase", "suitcase_handle", "suitcase_rail", "suitcase_rail"],
            )
            left, right = [p.mean(0) for _, p in family[-2:]]
            opening = tuple((left + right) * 0.5)
            for _, poly in family:
                self.assertLess(
                    cv.pointPolygonTest(poly.astype("f"), opening, False), 0
                )
                self.assertGreater(cv.contourArea(poly.astype("f")), 0)
                self.assertTrue(
                    np.logical_and(poly >= 0, poly <= gray.shape[::-1]).all()
                )

    def test_no_grip_or_unpaired_rail_or_no_support(self):
        for omit in ("rail", "grip", "case"):
            with self.subTest(omit=omit):
                self.assertEqual(list(propose(example(omit=omit))), [])

    def test_reject_slatted_panel(self):
        gray = example()
        for x in (42, 66):
            cv.line(gray, (x, 39), (x, 63), 25, 1)
        cv.rectangle(gray, (41, 37), (67, 39), 28, -1)
        self.assertEqual(list(propose(gray)), [])

    def test_disjoint_handles(self):
        gray = np.hstack([example(), example(6)])
        self.assertEqual(len(list(propose(gray))), 2)

    def test_uniform_and_tiny(self):
        for shape in ((9, 160), (160, 8), (160, 110)):
            self.assertEqual(list(propose(np.zeros(shape, "u1"))), [])
