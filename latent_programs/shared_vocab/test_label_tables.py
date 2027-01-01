"""Tests for learning, support, proposal geometry and role-independent probes."""

import json
import unittest

import cv2 as cv
import numpy as np

from . import label_reliability, label_tables, proposal_outline, table_probe
from .region_primitives import boxes


class Discovery(unittest.TestCase):
    def test_pairs_recover_exclusive_choice(self):
        # Neither feature alone can separate agreement from disagreement.
        fields = {"edge": np.tile([0, 0, 1, 1], 20), "rim": np.tile([0, 1, 0, 1], 20)}
        group = np.repeat(np.arange(20), 4)
        where = fields["edge"] == fields["rim"]
        freq = dict(label_tables.background(fields))
        rules = label_tables.discover(fields, freq, group, np.flatnonzero(where))
        self.assertEqual(len(rules), 1)
        scores = label_tables.score(fields, {"tables": rules})
        np.testing.assert_array_equal(scores > 0, where)
        self.assertEqual(
            label_tables.discover(fields, freq, group, np.flatnonzero(~where)[:4]), []
        )

    def test_duplicate_measurements_do_not_support_a_photo(self):
        fields = {"a": np.arange(3).repeat(7), "b": np.zeros(21, int)}
        group = fields["a"]
        baseline = dict(label_tables.background(fields))
        # Each positive cell is unique to one photograph.
        self.assertEqual(
            label_tables.discover(fields, baseline, group, np.arange(21)), []
        )
        self.assertEqual(label_tables.discover(fields, baseline, group, [0] * 8), [])
        with self.assertRaises(ValueError):
            label_tables.discover(fields, baseline, group, [-1])

    def test_fixed_bins(self):
        g = label_tables.discretize(
            {"width": [-1, 0, 0.5, 6, 20]}, {"width": list(range(7))}
        )
        np.testing.assert_array_equal(g["width"], [0, 0, 1, 6, 7])
        with self.assertRaises(ValueError):
            label_tables.discretize({"width": [np.nan]}, {"width": list(range(7))})

    def test_tied_calibration(self):
        a = [[1, 0], [2, 1], [2, 0], [2, 1], [2, 1]]
        b = label_reliability.thresholds(a)
        self.assertEqual(b, label_reliability.thresholds(a[::-1]))
        self.assertEqual(label_reliability.agreement(0, b), 0)
        self.assertEqual(label_reliability.agreement(2, b), 3 / 14)
        self.assertEqual(label_reliability.thresholds(a[:-1]), [])
        with self.assertRaises(ValueError):
            label_reliability.thresholds([[1, 2]])

    def test_contour_is_short_and_measured(self):
        g = np.zeros((80, 120), "u1")
        cv.circle(g, (40, 42), 24, 220, -1)
        shapes = [proposal_outline.trace(g, q) for q in boxes(g)]
        q = next(s for s in shapes if s is not None)
        self.assertTrue(5 <= len(q) <= 12)
        self.assertIsNone(proposal_outline.trace(g, [0, 0, 120, 10]))
        with self.assertRaises(ValueError):
            proposal_outline.trace(g, [0, 0, 120, 90])

    def test_bank_support_and_abstention(self):
        bank = json.loads(table_probe.BANK.read_bytes())
        roles = bank["models"]
        self.assertEqual(len(roles), 214)
        self.assertEqual(sum(r["object_class"] for r in roles.values()), 80)
        self.assertEqual(sum(bool(r["tables"]) for r in roles.values()), 83)
        self.assertEqual(sum(bool(r["agreement"]) for r in roles.values()), 33)
        for r in roles.values():
            names = [k for term in r["tables"] for k in term["fields"]]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(k in bank["cuts"] for k in names))
            self.assertTrue(all(len(term["log_lift"]) == 64 for term in r["tables"]))
        g = np.zeros((4, 4), "u1")
        z, trace = table_probe.encode(g, bank, "test")
        self.assertFalse(z["structure"])
        self.assertFalse(trace)
        with self.assertRaises(ValueError):
            table_probe.encode(g, bank, "test", roles=["unknown_role"])

    def test_decision_is_replayable(self):
        bank = json.loads(table_probe.BANK.read_bytes())
        g = np.random.default_rng(12).integers(0, 255, (100, 160), dtype="u1")
        z, trace = table_probe.encode(g, bank, "test", raw=True)
        self.assertEqual(len(trace), 1)
        case = trace[0]
        self.assertAlmostEqual(
            sum(t["log_lift"] for t in case["terms"]), case["log_lift"], places=5
        )
        self.assertEqual(
            (z, trace),
            table_probe.encode(g, bank, "test", raw=True, roles=[case["role"]]),
        )
        self.assertEqual(set(z["structure"]["pieces"][0]), {"role", "form", "outline"})
        self.assertEqual(
            table_probe.encode(g, bank, "test", roles=["door_knob"])[1], []
        )
