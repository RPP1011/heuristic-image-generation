"""Controls for continuing a measured outline and resolving conflicting parts."""

import json
import unittest

import numpy as np

from . import hem_shape, overlap_shape
from .object_shapes import SPINDLE_RULE, layer
from .test_stride_shape import anchor, frame


class ExtentTest(unittest.TestCase):
    def test_visible_end_and_neighbor(self):
        body, head = anchor()
        g = np.zeros((83, 160), "u1")
        g[22:49, 40:60] = 220
        self.assertIsNone(hem_shape.extend(g, body, head))
        g[22:65, 40:60] = 220
        q, details = hem_shape.extend(g, body, head)
        self.assertGreater(q[4, 1], body[4, 1])
        self.assertGreater(details["vertical_support"], 0.8)
        np.testing.assert_array_equal(q[:4], body[:4])
        np.testing.assert_array_equal(q[6:], body[6:])
        self.assertIsNone(hem_shape.extend(g, body, head, [head + [0, 35]]))
        self.assertIsNone(hem_shape.extend(g, q, head))

    def test_existing_leg_is_protected(self):
        g = np.zeros((83, 160), "u1")
        g[22:65, 40:60] = 220
        group = frame()
        group.size = np.array(g.shape[1::-1])
        group.add(
            "leg",
            "fabric",
            np.array([[45, 46], [53, 46], [54, 62], [46, 62]]),
            "separate shin",
            0,
        )
        self.assertEqual(hem_shape.refine(g, group), 0)
        self.assertEqual(hem_shape.refine(g * 0, frame()), 0)

    def test_judgments_are_disjoint(self):
        def ids(name):
            return {
                i
                for i, *_ in json.loads(
                    (hem_shape.HERE / f"hem_{name}.json").read_bytes()
                )
            }

        self.assertFalse(ids("marks") & ids("review"))
        f = hem_shape.measurements(np.zeros((110, 150), "u1"), 44, 32, 9)
        for k, t, w in hem_shape.parameters()["tests"]:
            self.assertEqual(f[k].shape, (len(hem_shape.levels), 1))
            self.assertTrue(-127 <= t <= 127)
            self.assertIsInstance(w, int)


class OverlapTest(unittest.TestCase):
    def test_dial_suppresses_only_its_own_conflict(self):
        body, _ = anchor()
        rect = np.array([[45, 9], [55, 9], [55, 21], [45, 21]])
        items = frame()
        items.add("person", "fabric", body + [40, 0], "shoulder")
        items.add("person_head", "skin", rect + [40, 0], "other", 2)
        items.add("clock", "frame", rect, "case")
        items.add("clock_face", "paper", rect, "dial", 4)
        self.assertEqual(overlap_shape.resolve(items), {0: "coincident dial"})
        self.assertEqual(
            [p.get("parent") for p, _, _ in items.rows], [None, 0, None, 2]
        )
        self.assertEqual(overlap_shape.resolve(items), {})

    def test_bowl_is_not_a_screen_and_axle_is_not_a_rider(self):
        body, head = anchor()
        vessel = np.array([[5, 3], [110, 3], [110, 65], [5, 65]])
        wheel = np.array([[35, 21], [65, 21], [65, 51], [35, 51]])
        self.assertTrue(overlap_shape.conflict(body, head, [("bowl", vessel)], False))
        self.assertIsNone(overlap_shape.conflict(body, head, [("tv", vessel)], False))
        self.assertTrue(overlap_shape.conflict(body, head, [("wheel", wheel)], False))
        self.assertIsNone(
            overlap_shape.conflict(body, head, [("wheel", wheel + [0, 20])], False)
        )
        self.assertIsNone(overlap_shape.conflict(body, head, [("wheel", wheel)], True))

    def test_stronger_backrest_replaces_only_overlapping_slats(self):
        rail = np.array([[10, 5], [60, 5], [60, 12], [10, 12]])
        bar = np.array([[15, 8], [20, 8], [20, 80], [15, 80]])
        earlier = "convergent backrest slats"
        rows = [
            ({"role": "chair"}, bar, earlier),
            ({"role": "chair_slat", "parent": 0}, bar + [25, 0], earlier),
            ({"role": "chair"}, bar + [100, 0], earlier),
            ({"role": "chair"}, rail, SPINDLE_RULE),
            ({"role": "chair_spindle", "parent": 3}, bar, SPINDLE_RULE),
        ]
        kept = layer(rows)
        self.assertEqual(len(kept), 3)
        self.assertEqual(kept[-1][0]["parent"], 1)
        np.testing.assert_array_equal(kept[0][1], bar + [100, 0])
