"""Synthetic checks on the matched sampler."""

import json
import unittest

import numpy as np

from assembly.part_generate import MODES, Sampler, energy, generate
from assembly.part_words import unpack


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.idx = np.random.default_rng(77).integers(
            0, [32, 32, 32, 8, 8, 8, 4, 64], size=(200, 5, 8), dtype=np.uint8
        )

    def test_unordered_rejection(self):
        sampler = Sampler(self.idx)
        self.assertFalse(sampler.novel(self.idx[0, ::-1]))
        x = self.idx[0].copy()
        x[:2] = self.idx[1, :2]
        self.assertFalse(sampler.novel(x))
        x[2] = self.idx[2, 2]
        self.assertTrue(sampler.novel(x))

    def test_paired_replay(self):
        rows = generate(self.idx, 5)
        self.assertEqual(rows, generate(self.idx, 5))
        json.dumps(rows, allow_nan=False)
        sampler = Sampler(self.idx)
        for row in rows:
            for name in MODES:
                base = self.idx[row["anchor"]]
                expected = base.copy()
                for step in row["steps"]:
                    i = step["donor_word_ids"][step["choice"][name]]
                    expected[step["slot"]] = sampler.words[i]
                actual = unpack(bytes.fromhex(row[name]["hex"]))
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(actual[:, 6], base[:, 6])
                self.assertEqual((actual != base).any(1).sum(), 3)
                self.assertTrue(sampler.novel(actual))

    def test_gap_and_overlap(self):
        x = np.tile([10, 10, 10, 3, 3, 3, 1, 0], (3, 1))
        x[:, 0] = [10, 14, 21]
        weights = energy(x, x[:1])
        self.assertEqual(weights.argmin(), 1)
