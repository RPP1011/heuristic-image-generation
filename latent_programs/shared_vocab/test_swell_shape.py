"""Multi-scale water support, rejected confounders, and editable layers."""

import json
import unittest

import cv2 as cv
import numpy as np

from . import ripple_shape, swell_shape
from .measure_ripple import target
from .object_shapes import search
from .room_rules import Pieces
from .test_ripple_shape import rippled


class SwellTest(unittest.TestCase):
    def test_coarse_spacing_and_contrast(self):
        field = rippled()
        self.assertEqual(ripple_shape.estimate(field), ripple_shape.combined(field))
        for sigma, rule in ((0.8, "multiple spacings"), (0.9, "fine contrast")):
            blurred = cv.GaussianBlur(field, (5, 5), sigma)
            self.assertIsNone(ripple_shape.estimate(blurred))
            result = ripple_shape.combined(blurred)
            self.assertEqual(result[:2], (0, 100))
            self.assertIn(rule, result[-1])
            items = Pieces(np.array([640, 400]))
            search(blurred, items, ["water", "boat"])
            self.assertEqual([p["role"] for p, _, _ in items.rows], ["water"])
            self.assertIn(rule, items.rows[0][2]["rule"])

    def test_no_repeat_no_surface(self):
        flat = rippled()
        bars = np.full_like(flat, 180)
        bars[::7] = 20
        for g in (
            flat.T,
            np.sort(flat, axis=0),
            bars,
            flat * 0,
            flat[:, :1].repeat(160, 1),
            flat[:15],
        ):
            for view in (g, cv.GaussianBlur(g, (5, 5), 0.8)):
                self.assertIsNone(ripple_shape.combined(view))

    def test_interval(self):
        self.assertIsNone(swell_shape.interval(np.full(10, -1)))
        v = np.full(10, -2.0)
        v[3:7] = 1.0
        self.assertEqual(swell_shape.interval(v)[:2], (3, 7))

    def test_fit_boundaries_and_runtime_fields(self):
        f = swell_shape.features(rippled())
        for k, t, w in swell_shape.parameters()["tests"]:
            self.assertEqual(f[k].shape, (10, 1))
            self.assertTrue(-127 <= t <= 127)
            self.assertIsInstance(w, int)

        def read(n):
            return json.loads((swell_shape.HERE / (n + ".json")).read_bytes())

        new = read("swell_marks")
        for s in ("ripple_fit", "ripple_check", "ripple_review"):
            self.assertFalse(new.keys() & read(s).keys())
        for mark in [*new.values(), *read("ripple_swell").values()]:
            self.assertEqual(target(mark).shape, (10, 1))
