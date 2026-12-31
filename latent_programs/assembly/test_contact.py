"""Invariants for matched generation, program replay and visible selections."""

import json
import unittest

import numpy as np

from .contact import MODES, RESULT, interfaces, produce, separation
from .program import WEIGHTS, Vocabulary, points, unpack
from .replay import apply, intervene
from .replicate import groups, paint, selections


class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS) as w:
            cls.model = Vocabulary(w, "learned")
        cls.report = json.loads(RESULT.read_text())

    def test_common_prefix_and_novelty(self):
        first = produce(self.model, 1, self.report["seed"])["rows"][0]
        self.assertEqual(first["attach"], self.report["rows"][0]["attach"])
        q = np.stack([unpack(bytes.fromhex(c["hex"])) for c in first["candidates"]])
        self.assertEqual(len(np.unique(q, axis=0)), 8)
        self.assertTrue((q[:, first["order"][:16]] == q[0, first["order"][:16]]).all())
        for v in q:
            self.assertEqual(int((self.model.index != v).sum(1).min()), 5)
        for key in MODES[1:]:
            self.assertEqual(
                min(first["candidates"], key=lambda c: c[key])["hex"], first[key]
            )

    def test_field_distance(self):
        first = self.report["rows"][0]["candidates"][0]
        q = unpack(bytes.fromhex(first["hex"]))
        ref = self.model.index[first["nearest_field_row"]]
        diff = self.model.decode(q).astype(float) - self.model.decode(ref)
        self.assertAlmostEqual(first["closest"], float(np.sum(diff**2)), places=6)

    def test_flat_interface(self):
        groups = np.zeros((32, 32, 32), int)
        groups[:, 16:] = 1
        a, b = interfaces(groups.ravel())
        self.assertEqual(len(a), 32**2)
        np.testing.assert_array_equal(b - a, 32)

    def test_attachment_mass(self):
        f = np.zeros((32, 32, 32))
        self.assertEqual(separation(f), [1] * 3)
        f[0, 0, 0] = 1
        f[0, 0, 2] = 1
        self.assertEqual(separation(f), [0.5] * 3)
        f[0, 1, 1] = 1
        self.assertEqual(separation(f), [0] * 3)

    def test_shift(self):
        xyz = np.zeros((2, 3))
        selected = np.array([True, False])
        moved = intervene(xyz, selected, [8, -1, 0])
        np.testing.assert_array_equal(xyz, 0)
        np.testing.assert_array_equal(moved, [[0.25, -1 / 32, 0], [0, 0, 0]])
        for invalid in ([32, 0, 0], [0.5, 0, 0], [1, 1], [-1, 0, -1, 0]):
            with self.assertRaises(ValueError):
                intervene(xyz, selected, invalid)
        with self.assertRaises(ValueError):
            intervene(moved, selected, [30, 0, 0])
        with self.assertRaises(ValueError):
            intervene(xyz, ~np.ones(2, bool), [1, 1, 1])

    def test_transfer(self):
        q = unpack(bytes.fromhex(self.report["rows"][5]["attach"]))
        xyz, i = points(self.model.decode(q))
        ids = groups(xyz, self.model.groups[i])
        snap = np.flatnonzero(ids["cut"] == 2)[0]
        masks = selections(xyz, ids, snap)
        self.assertTrue(all(mask[snap] for mask in masks.values()))
        self.assertEqual(masks["near"].sum(), masks["cut"].sum())
        strip, trace = apply(self.model, q, [], None, piece=2, shift=[8, 0, 0])
        self.assertEqual(trace["selected_points"], masks["cut"].sum())
        self.assertEqual(trace["selected_points"], 839)
        self.assertEqual(strip.shape, (128, 384, 3))
        self.assertEqual(trace["changed_cells"], 0)
        self.assertFalse(paint(xyz, np.zeros(len(xyz), bool), 0).any())
        self.assertTrue(paint(xyz, masks["cut"], 0).any())


if __name__ == "__main__":
    unittest.main()
