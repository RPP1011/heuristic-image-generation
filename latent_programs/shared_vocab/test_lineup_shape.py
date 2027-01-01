"""Thresholds, order independence and ownership of shared supporting planes."""

import unittest

import numpy as np

from . import lineup_shape as ls
from . import setting_shape as tables
from .coverage_study import combine, objects


class StreetAndTable(unittest.TestCase):
    def setUp(self):
        self.size = np.array([160, 100])
        self.car = ls.outline("car", (55, 53, 25, 18)) / self.size
        self.table = np.array([[0.0, 0.4], [1.0, 0.4], [1.0, 1.0], [0.0, 1.0]])
        self.candidate = ("car", self.car, {"fit": 5.1})
        self.plane = ("dining_table", self.table, {"depth": 0.4})

    def test_weak_inputs(self):
        noise = np.random.default_rng(21).integers(0, 256, (100, 160), dtype="u1")
        bands = np.zeros_like(noise)
        bands[::5] = 230
        for g in [noise, np.zeros_like(noise), bands, bands.T, noise[:18]]:
            self.assertEqual(ls.detect(g), [])

    def test_measurements_are_independent(self):
        gray = np.random.default_rng(172).integers(0, 256, (100, 160), dtype="u1")
        boxes = [(8, 8, 12, 9), (91, 81, 20, 13), (110, 65, 35, 16)]
        direct = ls.describe(gray, boxes)
        for v, b in zip(direct, boxes, strict=True):
            np.testing.assert_allclose(
                v, ls.describe(gray, [b])[0], rtol=1e-5, atol=1e-5
            )
        self.assertTrue(np.isfinite(direct).all())

    def test_separate_rims(self):
        g = np.zeros((100, 160), "u1")
        a = np.ones((3, 20))
        a[:, :4] = [[40, 61, 19, 0.65], [42, 62, 18, 0.65], [43, 63, 20, 0.65]]
        self.assertIsNone(tables.support(g, a))
        a[2, 0] = 111
        value, centers = tables.support(g, a)
        self.assertEqual(len(centers), 2)
        self.assertGreater(value, 0)
        self.assertEqual(len(tables.arcs(g, [])), len(tables.arcs(g, a)))

    def test_separate_vehicles_and_conflicts(self):
        moved = ("car", self.car + [0.38, 0], {})
        rows = ls.insert(
            [], self.size, [self.candidate, self.candidate, moved], trace=True
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0][2]["uncertain"])
        self.assertEqual(rows[0][2]["inferred_role"], "car")
        busy = [({"role": "bus"}, self.car * self.size, "earlier")]
        self.assertIs(ls.insert(busy, self.size, [self.candidate]), busy)

    def test_support_preserves_ownership(self):
        q = self.car * self.size
        prior = [
            ({"role": "person"}, q, "a"),
            ({"role": "person_head", "parent": 0}, q, "b"),
        ]
        record = {
            "size": self.size.tolist(),
            "before": [],
            "tested": [],
            "selected": prior,
        }
        updated = objects(record, [self.plane, self.plane])
        rows = combine(updated, "after")
        self.assertEqual(
            [p["role"] for p, _, _ in rows], ["dining_table", "person", "person_head"]
        )
        self.assertEqual(rows[2][0]["parent"], 1)
        self.assertEqual(prior[1][0]["parent"], 0)
        self.assertEqual(combine(updated, "before"), [])
        self.assertEqual(combine(updated, "all_candidates"), [])
        self.assertIs(objects(updated, [self.plane]), updated)
        full = prior * 48
        self.assertIs(ls.insert(full, self.size, [self.plane, self.candidate]), full)
        road = [({"role": "road"}, q, "earlier")]
        self.assertIs(ls.insert(road, self.size, [self.plane]), road)
