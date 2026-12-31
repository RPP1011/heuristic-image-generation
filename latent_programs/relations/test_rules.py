import unittest

import numpy as np

from relations.data import reserve, unique, vector
from relations.model import change, reflow
from relations.rules import Rules, terms


class RuleTests(unittest.TestCase):
    def test_holdout_both_directions(self):
        for a in ("cat", "bed", "person"):
            for b in ("desk", "book", "apple"):
                self.assertEqual(reserve(a, b), reserve(b, a))

    def test_geometry_axis_and_scale(self):
        a = [1, 2, 3, 1]
        b = [4, 5, 2, 4]
        dx, dy, z = vector(a, b)
        self.assertGreater(dx, 0)
        self.assertLess(dy, 0)
        self.assertLess(z, 0)
        np.testing.assert_allclose(vector(b, a), [dx, -dy, -z])
        np.testing.assert_allclose(
            vector([x * 3 for x in a], [x * 3 for x in b]), [dx, dy, z]
        )

    def test_duplicate_foreground_is_skipped(self):
        x = {"category_id": 1, "area": 2500, "bbox": [2, 5, 50, 50], "iscrowd": 0}
        self.assertEqual(unique([x, x], 100, 100), {})
        self.assertEqual(
            unique([x, {**x, "category_id": 2, "iscrowd": 1}], 100, 100), {1: x["bbox"]}
        )

    def test_exact_contributions(self):
        rules = Rules()
        a, b, c = "dog", "bed", "sits on"
        pred = rules.predict(a, b, c)
        logits = sum(rules.table[k] for k in terms(a, b, c) if k in rules.table)
        difference = logits[pred["template"]] - logits[pred["runner"]]
        self.assertAlmostEqual(sum(pred["contributions"].values()), difference)
        self.assertGreaterEqual(difference, 0)
        self.assertEqual(len(rules.centers), 24)
        self.assertFalse(any(k.startswith("pair ") for k in rules.table))

    def test_chain_edit_preserves_appearance_and_other_edges(self):
        layers = [
            {"size": [0.25, 0.25], "center": [x, 0.5], "color": "red"}
            for x in (0.2, 0.5, 0.8)
        ]
        edges = [
            {"i": i, "j": i + 1, "vector": [-0.5, 0, 0], "hard": "left", "weight": 1}
            for i in (0, 1)
        ]
        p = reflow({"base": layers, "edges": edges, "layers": layers})
        p["layers"][2]["color"] = "green"
        q = change(p, 0, hard="above")
        self.assertEqual(q["layers"][2]["color"], "green")
        self.assertEqual(p["edges"][0]["hard"], "left")
        self.assertEqual(q["edges"][1], p["edges"][1])
        self.assertLess(q["layers"][0]["center"][1], q["layers"][1]["center"][1])
        with self.assertRaises(ValueError):
            change(p, 0, vector=[0, 0, float("nan")])
