"""Check trace geometry, handling missing labels, and the published aggregates."""

import json
import unittest

import numpy as np

from discovery.review import SET
from quality.fit import SIDE, XY

from .evaluate import COLUMNS, report, votes
from .trace import MODELS, ROOT, location


class TestProvenance(unittest.TestCase):
    def test_geometry(self):
        estimate = np.zeros((128, 128), "f")
        estimate[16:-16, 16:-16] = 1
        inside = np.ones((SIDE, SIDE), bool)
        a = location(estimate, False, XY, inside).reshape(inside.shape)
        b = location(estimate, True, XY, inside).reshape(inside.shape)
        np.testing.assert_array_equal(a, b[:, ::-1])
        d = location(estimate, False, XY + np.float32([1, 0]), inside).reshape(
            inside.shape
        )
        np.testing.assert_array_equal(a[:, 1:], d[:, :-1])
        self.assertEqual(a[SIDE // 2, SIDE // 2], 32 * 16 + 16)

    def test_votes(self):
        a, b = np.zeros((2, 32, 32), bool)
        a[0, 0] = True
        b[0, :2] = True
        ids = ["one", "two", "three"]
        labels = {k: {"subject": a, "rival": b} for k in ids[:2]}
        labels[ids[-1]] = {"rival": b}
        sites = np.tile([0, 1, 2, 1024], (3, 1))
        weights = np.tile([[0.5], [0.3], [0.2]], (1, 4))
        v = votes("subject", ids, sites, weights, labels)
        self.assertEqual(len(v), len(COLUMNS))
        np.testing.assert_allclose(
            v,
            [
                1 / 6,
                1 / 6,
                1 / 3,
                1 / 3,
                0.25,
                0.25,
                0.5,
                0,
                0.2,
                0.2,
                0.4,
                0.2,
                0.75,
                0,
                0.25,
                0,
                0.25,
                0,
                1,
            ],
        )

    def test_replay(self):
        records = json.loads((ROOT / "evaluation.json").read_text())
        maps = json.loads((ROOT / "maps.json").read_text())
        self.assertEqual(set(records), set(SET["words"]))
        train = set(SET["train"])
        for method, model in MODELS.items():
            audit = json.loads((model.ROOT / "base-sources.json").read_text())
            n = singles = pairs = 0
            for w, data in records.items():
                for i, row in enumerate(data[method]):
                    src = maps[w][method][i]
                    self.assertEqual(src["source_ids"], audit[w][i]["sources"])
                    self.assertTrue(set(src["source_ids"]) <= train)
                    self.assertEqual(src["singles"], row["singles"])
                    self.assertEqual(src["pairs"], row["pairs"])
                    n += 1
                    singles += row["singles"]
                    pairs += row["pairs"]
                    f = np.array(row["values"])
                    np.testing.assert_allclose(f[:16].reshape(4, 4).sum(1), 1.0)
                    self.assertAlmostEqual(f[16], f[14] + f[15])
                    self.assertAlmostEqual(f[0], (f[13] + 2 * f[14] + 3 * f[15]) / 3)
            self.assertEqual((n, singles, pairs), (379, 256, 400))
        self.assertEqual(
            report(records), json.loads((ROOT / "results.json").read_text())
        )
