"""Synthetic caption probes. No photos or learned models."""

import json
import unittest

from scenery.words import probe


class WordProbeTests(unittest.TestCase):
    def setUp(self):
        self.train = {i: i % 2 for i in range(20)}
        self.test = {i: i % 2 for i in range(20, 40)}
        self.captions = {
            i: ["the nebula" if i % 2 else "a sonnet", "common token"]
            for i in range(40)
        }

    def test_association_and_determinism(self):
        self.captions[0].extend(["Rare rare!"] * 5 + ["SONNET"] * 3)
        result = probe(self.train, self.test, self.captions)
        json.dumps(result, allow_nan=False)
        cluster = result["clusters"]["0"]
        self.assertEqual(cluster["words"], ["sonnet"])
        self.assertEqual(cluster["stats"]["sonnet"]["train_df"], 10)
        self.assertEqual(cluster["stats"]["sonnet"]["hits"], 10)
        self.assertEqual(result["hits"], 20)
        self.assertEqual(result["expected_hits"], 10)
        self.assertEqual(result["enrichment"], 2)
        self.assertLess(result["permutation"]["p_value"], 0.01)
        reverse = dict(reversed(list(self.test.items())))
        self.assertEqual(result, probe(self.train, reverse, self.captions))

    def test_no_selection_on_test_and_no_double_counting(self):
        for i in self.train:
            if self.train[i] == 0:
                self.captions[i].append("lilt")
        for i in self.test:
            self.captions[i] = ["lilt sonnet unseen"] if i < 24 else ["unseen"]
        result = probe(self.train, self.test, self.captions)
        self.assertEqual(result["clusters"]["0"]["words"], ["lilt", "sonnet"])
        self.assertEqual(result["clusters"]["1"]["words"], ["nebula"])
        self.assertEqual(result["hits"], 2)
        self.assertEqual(result["expected_hits"], 2)
        self.assertEqual(result["enrichment"], 1)
        self.assertIsNone(result["clusters"]["1"]["enrichment"])

    def test_unbalanced_assignments_and_empty_support(self):
        test = {20: 0, 22: 0, 23: 0, 25: 2}
        result = probe(self.train, test, self.captions)
        self.assertEqual(result["clusters"]["2"]["words"], [])
        self.assertIsNone(result["clusters"]["1"]["rate"])
        self.assertEqual(result["expected_hits"], 1.5)
        self.assertEqual(result["hits"], 2)
        result = probe({1: 0, 2: 0}, test, self.captions)
        self.assertIsNone(result["enrichment"])
        self.assertEqual(result["permutation"]["p_value"], 1)
        json.dumps(result, allow_nan=False)

    def test_reject_bad_splits(self):
        for test in [{1: 2}, {}, {99: 0}]:
            with self.assertRaises(ValueError):
                probe(self.train, test, self.captions)


if __name__ == "__main__":
    unittest.main()
