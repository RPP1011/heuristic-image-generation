import unittest

from benchmarks.geneval2.audit import audit


class Aggregate(unittest.TestCase):
    def test_weight_per_prompt(self):
        rows = [{"vqa_list": [0, 1]}, {"vqa_list": [0]}]
        out = audit(rows, [[0.25, 1.0], [0.25]])
        self.assertAlmostEqual(out["soft_tifa_am"], 43.75)
        self.assertAlmostEqual(out["soft_tifa_gm"], 37.5)

    def test_bad_coverage_or_values(self):
        for scores in ([], [[]], [[1, 1]], [[None]], [[True]], [[float("nan")]]):
            with self.assertRaises(ValueError):
                audit([{"vqa_list": [0]}], scores)
