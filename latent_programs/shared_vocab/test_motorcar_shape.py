"""Verify the new RGB search separately from location and scene bookkeeping."""

import json
import unittest

import numpy as np

from . import motorcar_shape as mc
from .coverage_study import vehicles


class Motorcar(unittest.TestCase):
    def setUp(self):
        self.size = np.array([160, 120])
        self.car = mc.lineup_shape.outline("car", [0.3, 0.56, 0.25, 0.25])
        self.glass = np.array([[0.25, 0.48], [0.35, 0.48], [0.37, 0.54], [0.23, 0.54]])
        self.family = (4.2, [("car", self.car), ("window_pane", self.glass)], {})
        self.other = (4.1, [("car", self.car + [0.35, 0])], {})

    def test_views_and_shapes(self):
        w, _, __ = mc.parameters()
        self.assertEqual(w.shape, (2, 10, 12, 8))
        raw = np.array([[4.0, 62, 34, 20, 0], [6.0, 61, 27, 20, 1]])
        np.testing.assert_allclose(mc.boxes(raw)[:, 3], [14.4, 9.3])
        g = np.zeros((96, 160, 3), "u1")
        self.assertEqual(mc.detect(g), [])
        self.assertEqual(mc.detect(g[:3]), [])

    def test_neighbors_do_not_contribute_to_features(self):
        rng = np.random.default_rng(833)
        g = rng.integers(256, size=(112, 160), dtype="u1")
        batch = np.array([[10, 30, 27, 13], [71, 64, 38, 28], [145, 89, 61, 28]])
        for f in [mc.compact, mc.describe]:
            np.testing.assert_allclose(f(g, batch)[1], f(g, batch[1:2])[0], atol=1e-5)

    def test_reversed_peak_is_local(self):
        q = self.car * self.size
        peaks = np.array([[48, 67.05, 40, 29.7], [130, 82, 10, 6]])
        self.assertAlmostEqual(mc.overlap(q, peaks), 1.0)
        self.assertEqual(mc.overlap(q, peaks[1:]), 0)
        self.assertEqual(mc.corroborate(None, []), [])

    def test_glass_needs_local_edges(self):
        g = np.full((120, 160), 180, "u1")
        box = [80, 60, 72, 52]
        self.assertIsNone(mc.aperture(g, box))
        g[41:54, :] = 40
        self.assertIsNone(mc.aperture(g, box))
        g[41:54, :60] = 180
        g[41:54, 100:] = 180
        q = mc.aperture(g, box)
        self.assertIsNotNone(q)
        np.testing.assert_allclose(q.mean(0), [80, 47.5], atol=3)
        self.assertIsNone(mc.aperture(g, [80, 60, 72, 33]))

    def test_two_cars_occlusion_and_existing_links(self):
        q = self.glass * self.size
        rows = [
            (v, q, "old")
            for v in (
                {"role": "wall"},
                {"role": "person"},
                {"role": "person_head", "parent": 1},
            )
        ]
        seen = [self.family, self.family, self.other]
        placed = mc.insert(rows, self.size, seen, trace=True)
        self.assertEqual(
            [p["role"] for p, _, _ in placed],
            ["wall", "car", "window_pane", "car", "person", "person_head"],
        )
        self.assertEqual(
            [p.get("parent") for p, _, _ in placed], [None, None, 1, None, None, 4]
        )
        self.assertTrue(placed[1][2]["uncertain"])
        self.assertEqual(rows[2][0]["parent"], 1)
        self.assertIs(mc.insert(placed, self.size, seen), placed)
        self.assertEqual(len(mc.insert(rows[:1] * 95, self.size, [self.family])), 95)

    def test_duplicate_vehicle_and_study_parity(self):
        bus = [({"role": "bus"}, self.car * self.size, "old")]
        self.assertIs(mc.insert(bus, self.size, [self.family]), bus)
        empty = {"size": self.size.tolist(), "before": [], "tested": []}
        seen = [self.family, self.other]
        traced = mc.insert([], self.size, seen, trace=True)
        result = vehicles(empty, seen)
        self.assertEqual(
            json.loads(json.dumps(result["selected"])),
            [[p, q.tolist(), t["rule"]] for p, q, t in traced],
        )
        self.assertIs(vehicles(result, seen), result)
