"""Checks on local extent, scene agreement, blocked evidence and object ownership."""

import json
import unittest

import numpy as np

from . import edge_words as ew
from . import span_shape as ss
from .coverage_study import spans


class TextileSpans(unittest.TestCase):
    def setUp(self):
        self.g = np.zeros((104, 160), "u1")
        self.size = np.asarray(self.g.shape[::-1])
        self.z = np.full((12, 12), -2, "f")
        self.z[5:, 1:11] = 1.6
        self.found = [ss.surface(self.g, self.z, 1.0, 4.0)]
        self.q = np.array([[20, 46], [30, 49], [28, 55], [22, 56]])

    def test_spatial_support(self):
        role, q, details = self.found[0]
        self.assertEqual(role, "bed")
        self.assertTrue(details["bridge"])
        self.assertFalse(details["needs_frame"])
        self.assertGreater(q[:, 1].min(), 0.32)
        self.assertTrue(np.all((q >= 0) & (q <= 1)))
        self.assertLessEqual(len(q), 12)
        self.assertIsNone(ss.surface(self.g, self.z[::-1], 3.0, 6.0))
        self.assertIsNone(ss.surface(self.g, np.full_like(self.z, -1), 6.0, 8.0))

    def test_gap_needs_room_evidence(self):
        self.z[:, 4:9] = -1
        found = [ss.surface(self.g, self.z, -0.8, 1.0)]
        rows = [({"role": "window"}, self.q, "window")]
        self.assertIs(ss.insert(rows, self.size, found), rows)
        rows.insert(0, ({"role": "wall"}, self.q, "wall"))
        self.assertEqual(len(ss.insert(rows, self.size, found)), 3)

    def test_editable_layer(self):
        parts = [
            {"role": "wall"},
            {"role": "window"},
            {"role": "person"},
            {"role": "person_head", "parent": 2},
        ]
        rows = [(p, self.q, "old") for p in parts]
        revised = ss.insert(rows, self.size, self.found, trace=True)
        self.assertEqual(
            [p["role"] for p, _, _ in revised],
            ["wall", "window", "bed", "person", "person_head"],
        )
        self.assertEqual(revised[-1][0]["parent"], 3)
        self.assertEqual(parts[-1]["parent"], 2)
        self.assertTrue(revised[2][2]["uncertain"])
        json.dumps(revised[2][2], allow_nan=False)
        self.assertIs(ss.insert(revised, self.size, self.found), revised)
        record = spans({"size": self.size.tolist(), "selected": rows}, self.found)
        self.assertEqual(record["selected"][-1][0]["parent"], 3)
        self.assertIs(spans(record, self.found), record)

    def test_conflicts(self):
        for role in ["bed", "dining_table", "sky", "oven", "chair_slat"]:
            rows = [({"role": role}, self.q, "")]
            self.assertIs(ss.insert(rows, self.size, self.found), rows)
        rows = [({}, self.q, "")] * 96
        self.assertIs(ss.insert(rows, self.size, self.found), rows)

    def test_motifs(self):
        g = np.random.default_rng(141).integers(
            0, 256, size=self.g.shape, dtype=np.uint8
        )
        self.assertFalse(ss.detect(self.g))
        self.assertFalse(ss.detect(g[:20]))
        self.assertFalse(ss.detect(g))
        _, centers, linear, _ = ss.parameters()
        self.assertEqual(centers.shape, (48, 128))
        self.assertEqual(ew.descriptor(g, centers).shape, linear[0].shape)
        self.assertTrue(np.isfinite(ew.judge(g, centers, linear)))
