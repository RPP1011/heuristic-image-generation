"""Prove the bounds on tiny fields, then reconstruct the retrospective tables."""

import itertools
import json
import unittest

import numpy as np

from .limits import ROOT, SWITCH, candidates, limits, summarize


def read(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


class TestLimits(unittest.TestCase):
    def test_all_cell_choices(self):
        masks = np.array(list(itertools.product((False, True), repeat=4))).reshape(
            -1, 2, 2
        )
        for target in masks[1:]:
            for a, b in itertools.combinations(masks, 2):
                bank = np.stack([a, b])
                stats = limits(target, bank)
                variants = np.where(masks, a, b)
                best = (
                    (variants & target).sum((1, 2)) / (variants | target).sum((1, 2))
                ).max()
                self.assertEqual(stats[2], best)
                self.assertGreaterEqual(stats[2], stats[1])
                self.assertGreaterEqual(stats[1], stats[0])

    def test_every_row(self):
        summary = read(ROOT, "limits")
        for split, panels in summary["panels"].items():
            keys, banks = candidates(split)
            matched = read(SWITCH, split + "-matches")
            self.assertEqual(set(panels), set(banks))
            prev = {}
            for group, (names, bank) in banks.items():
                self.assertEqual(names, panels[group]["methods"])
                rows = read(ROOT, split + "-" + group + "-limits")
                table = panels[group]
                self.assertEqual({"methods": names, **summarize(rows)}, table)
                for actual, expected in zip(rows, matched, strict=True):
                    k, w, _, r = actual
                    self.assertEqual(actual[:3], expected[:3])
                    self.assertEqual(r[0], expected[-1][0][0])
                    if group == "switch":
                        self.assertEqual(r[1], max(s[0] for s in expected[-1]))
                    before = prev.get((k, w), [0] * 9)
                    for i in (1, 2, 4):
                        self.assertGreaterEqual(r[i], before[i])
                    self.assertGreaterEqual(r[2], r[1])
                    self.assertAlmostEqual(r[4] + r[5], 1)
                    self.assertAlmostEqual(r[4] / (1 + r[6]), r[2])
                    prev[k, w] = r
                self.assertEqual(len(keys), len(bank))
