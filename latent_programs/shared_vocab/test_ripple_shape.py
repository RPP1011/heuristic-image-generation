"""Isolate texture, an intervening object, and the order of editable layers."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import hull_shape, ripple_shape
from .measure_ripple import target
from .object_shapes import layer, search
from .room_rules import Pieces


def rippled():
    field = np.random.default_rng(24).normal(160, 46, (100, 160)).astype("f")
    return cv.GaussianBlur(field, (7, 1), 1.75).clip(0, 255).astype("u1")


class WaterTest(unittest.TestCase):
    def test_direction_and_separation(self):
        field = rippled()
        self.assertEqual(ripple_shape.estimate(field)[:2], (0, 100))
        self.assertFalse(list(hull_shape.propose(field)))
        for control in [
            field.T,
            field * 0,
            field[:, :1].repeat(160, axis=1),
            field[::2, :21],
            np.sort(field, axis=0),
        ]:
            self.assertIsNone(ripple_shape.estimate(control))

    def test_move_the_span_with_fixed_surface(self):
        outputs = []
        for u in (44, 60):
            field = rippled()
            field[45:61, u : u + 54] = 27
            items = Pieces(np.array([640, 400]))
            with patch.object(
                ripple_shape, "estimate", wraps=ripple_shape.estimate
            ) as fn:
                search(field, items, ["water", "boat"])
                self.assertEqual(fn.call_count, 1)
            self.assertEqual(
                [p["role"] for p, _, _ in items.rows], ["water", "boat", "hull"]
            )
            self.assertEqual(items.rows[2][0]["parent"], 1)
            outputs.append([q / 4 for _, q, _ in items.rows])
            field[:, u + 18 : u + 36] = rippled()[:, u + 18 : u + 36]
            self.assertIsNone(hull_shape.chord(field, 0, 100))
        np.testing.assert_equal(outputs[0][0], outputs[1][0])
        for old, new in zip(outputs[0][1:], outputs[1][1:], strict=True):
            np.testing.assert_allclose(new, old + [16, 0], atol=2.1)

    def test_shape_alone_cannot_claim_water(self):
        flat = np.full((100, 160), 160, "u1")
        flat[45:61, 53:107] = 25
        self.assertIsNotNone(hull_shape.chord(flat, 0, 100))
        self.assertFalse(list(hull_shape.propose(flat)))

    def test_resolve_a_rider_before_scoring(self):
        q = np.array([[20, 20], [50, 20], [50, 50], [20, 50]])
        rows = [
            ({"role": "person"}, q, ""),
            ({"role": "person_head", "parent": 0}, q, ""),
            ({"role": "water"}, q, ""),
            ({"role": "boat"}, q, ""),
            ({"role": "hull", "parent": 3}, q, ""),
        ]
        answer = layer(rows)
        self.assertEqual(
            [p["role"] for p, _, _ in answer],
            ["water", "boat", "hull", "person", "person_head"],
        )
        self.assertEqual(
            [p.get("parent") for p, _, _ in answer], [None, None, 1, None, 3]
        )

    def test_periodic_bars_are_not_crests(self):
        stripes = np.full((120, 160), 185, "u1")
        stripes[::7] = 40
        self.assertTrue(ripple_shape.repeating_bars(stripes))
        self.assertFalse(ripple_shape.repeating_bars(rippled()))
        self.assertIsNone(ripple_shape.estimate(stripes))

    def test_mark_format(self):
        self.assertEqual(target("3a").sum(), 7)
        self.assertFalse(target("-").any())
        with self.assertRaises(ValueError):
            target("85")
