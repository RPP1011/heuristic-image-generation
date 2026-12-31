"""Verify the area calculation and unit of resampling."""

import json
import unittest

import numpy as np

from .diagnosis import OUT, area, compare, evaluate


class TestFraming(unittest.TestCase):
    def test_area(self):
        cells = [{"opacity": v, "width": 4, "height": 4} for v in (31, 16, 15)]
        group = {"parts": cells, "width": 200, "height": 75, "angle": 35}
        self.assertEqual(area(group), 48 / 65536)
        self.assertEqual(compare(0.5, 0.125), [0.125, 0.5, 2.0, 1])
        self.assertEqual(compare(0, 0), [1 / 2048, 1 / 2048, 0.0, 0])

    def test_balanced(self):
        areas = {"a": [0.5] * 4, "b": [0.25] * 4, "c": [0.125] * 4}
        pairs = {"a b": {"metrics": [0.25, 0.5, 1, 0]}}
        # Three correct predictions in one photo, one reversed in another.
        values = [
            [10, "a", 128],
            [10, "b", 64],
            [10, "c", 32],
            [11, "a", 10],
            [11, "b", 100],
            [12, "b", 50],
        ]
        data, rows = evaluate(areas, pairs, values)
        self.assertEqual(data["rank_agreement"][0], 0.5)
        self.assertEqual(data["common_pairs"], ["a b"])
        self.assertEqual(set(rows), {10, 11})
        self.assertEqual(data["pair_observations"], 4)

    def test_replay(self):
        plans = json.loads((OUT / "projected.json").read_text())
        observations = json.loads((OUT / "observations.json").read_text())
        rows = [
            [i, w, round(1024 * a)]
            for i, m in observations.items()
            for w, a in m.items()
        ]
        result, _ = evaluate(plans["areas"], plans["pairs"], rows)
        frozen = json.loads((OUT / "diagnosis.json").read_text())
        self.assertEqual(frozen.keys(), result.keys())
        for k, v in result.items():
            if k in ("common_pairs", "fields"):
                self.assertEqual(v, frozen[k])
            else:
                np.testing.assert_allclose(v, frozen[k])
