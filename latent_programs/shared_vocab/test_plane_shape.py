"""Structural room rules and the independent surface review."""

import json
import unittest

import numpy as np

from . import audit_planes as audit
from . import measure_planes
from . import plane_shape as ps
from .coverage_study import planes


class RoomSurfaces(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((96, 128), "u1")
        self.scene = {"room": 3.0, "w": 2.0, "f": 3.0, "c": 2.0}
        self.fields = {k: np.full((12, 12), -3.0, "f") for k in "wfc"}
        self.fields["w"][3:8, :] = 3.0
        self.fields["f"][8:] = 3.0
        self.fields["c"][:3] = 3.0
        self.found = ps.select(self.gray, self.scene, self.fields)
        self.size = np.array([128, 96])

    def test_only_joint_evidence(self):
        self.assertEqual([r for r, _, _ in self.found], list(ps.ROLES))
        self.assertFalse(ps.select(self.gray, dict(self.scene, room=-3), self.fields))
        for v in self.fields.values():
            v[:] = -3.0
        self.assertFalse(ps.select(self.gray, self.scene, self.fields))
        for role, q, votes in self.found:
            self.assertGreaterEqual(len(q), 3)
            self.assertLessEqual(len(q), 12)
            self.assertTrue(np.all((q >= 0) & (q <= 1)))
            self.assertTrue(votes["surface"] > 0)

    def test_edge_contacts(self):
        fields = {k: np.full((12, 12), -3.0, "f") for k in "wfc"}
        fields["c"][4:7] = 4.0
        fields["f"][6:9] = 4.0
        self.assertFalse(ps.select(self.gray, self.scene, fields))

    def test_insert_retains_parents(self):
        q = np.array([[0, 41], [11, 41], [10, 60], [3, 60]])
        rows = [
            ({"role": "person"}, q, "found"),
            ({"role": "person_head", "parent": 0}, q, "part"),
        ]
        new = ps.insert(rows, self.size, self.found, trace=True)
        self.assertEqual(new[-1][0]["parent"], 3)
        self.assertEqual(rows[-1][0]["parent"], 0)
        self.assertIs(new[-2][1], q)
        self.assertTrue(new[0][2]["uncertain"])
        json.dumps(new[0][2], allow_nan=False)
        self.assertIs(ps.insert(new, self.size, self.found), new)
        cached = planes({"selected": rows, "size": self.size.tolist()}, self.found)
        self.assertEqual(cached["selected"][-1][0]["parent"], 3)
        self.assertIs(planes(cached, self.found), cached)

    def test_capacity_and_conflicts(self):
        q = self.found[0][1] * self.size
        rows = [({"role": "sky"}, q, "")]
        self.assertIs(ps.insert(rows, self.size, self.found), rows)
        rows = [({"role": "tv"}, q, "")]
        self.assertIs(ps.insert(rows, self.size, self.found[:1]), rows)
        rows = [({}, q, "")] * 95
        self.assertEqual(len(ps.insert(rows, self.size, self.found)), 96)

    def test_controls(self):
        self.assertFalse(ps.detect(self.gray))
        rng = np.random.default_rng(748)
        noise = rng.integers(0, 256, size=self.gray.shape, dtype=np.uint8)
        self.assertFalse(ps.detect(noise))
        self.assertFalse(ps.detect(noise[:24]))
        scene, local = ps.parameters()
        self.assertEqual(set(scene), set(self.scene))
        fields = ps.scores(noise, local)
        self.assertEqual(set(fields), set(self.fields))
        for values in fields.values():
            self.assertTrue(np.isfinite(values).all())
            self.assertEqual(values.shape, (12, 12))

    def test_reference_and_control(self):
        rect = ["w", 0, 0, 10, 5]
        self.assertEqual(measure_planes.coverage([rect]).shape, (144, 3))
        sample = audit.region([128, 96], rect[1:])
        self.assertEqual(audit.score([sample, sample], [sample])["matched"], 1)
        self.assertEqual(audit.score([], [])["matched"], 0)
        self.assertEqual(audit.score([sample], [])["best_iou"], [0.0])
        self.assertGreater(
            audit.score([audit.strip(sample)], [sample])["best_iou"][0], 0.94
        )
        with self.assertRaises(ValueError):
            measure_planes.coverage([["f", 0, 2, 12, 10]])
