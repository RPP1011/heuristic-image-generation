import hashlib
import json
import unittest

import numpy as np

from codec import heldout, normalize
from compositions import PLACE, RADII, Compositions, members, replace_group
from program import ROOT, Model
from rules import library


class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Model()
        cls.g = Compositions(cls.m)
        cls.x = cls.m.generate("sky", 11)[0]
        cls.stats = json.loads((ROOT / "run/groups.json").read_text())

    def test_partition(self):
        for r in RADII:
            all_groups = members(np.arange(1024), r)
            unique = np.unique(all_groups, axis=0)
            self.assertEqual(unique.shape, (256, 4))
            np.testing.assert_array_equal(np.sort(unique.ravel()), np.arange(1024))
            self.assertTrue((all_groups == np.arange(1024)[:, None]).any(1).all())

    def test_blind_prediction(self):
        x = self.x.copy()
        for row, col in [(0, 0), (0, 31), (17, 16), (31, 31)]:
            x[..., 4] = 4
            a = self.g.inspect(x, row, col)
            x[row, col, 3] ^= 211
            b = self.g.inspect(x, row, col)
            for k in a:
                np.testing.assert_allclose(a[k], b[k], rtol=0, atol=0)
            self.assertTrue((a["maps"][:, row, col] == 0).all())
            np.testing.assert_allclose(a["heads"].sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(
                a["original"], self.m.attention(x, row, col)[0], atol=1e-6
            )
        flat = self.g.inspect(np.zeros_like(x), 0, 0)
        np.testing.assert_allclose(flat["multiscale"], flat["local"], atol=1e-7)

    def test_reuse(self):
        for r in RADII:
            dest = replace_group(self.x, 15, 2, r, [1, 2, 3, 4], 8)
            affected = np.zeros(1024, bool)
            affected[members(15 * 32 + 2, r)] = True
            inside = affected.reshape(32, 32).repeat(4, 0).repeat(4, 1)
            noisy = (self.m.decode(dest) != self.m.decode(self.x)).any(-1)
            self.assertTrue(noisy.any())
            self.assertFalse(noisy[~inside].any())
            np.testing.assert_array_equal(dest[..., :3], self.x[..., :3])

    def test_results(self):
        f = ROOT / "run"
        self.assertEqual(
            hashlib.sha256((f / "book.npy").read_bytes()).hexdigest(),
            self.stats["book_sha256"],
        )
        with np.load(f / "group_trials.npz") as data:
            self.assertTrue(heldout(data["sources"]).all())
            self.assertEqual(len(set(data["sources"])), 960)
            self.assertEqual(data["queries"].shape, (960, 12))
            for k, metric in self.stats["scores"].items():
                self.assertAlmostEqual(metric["accuracy"], data["hits_" + k].mean())
                self.assertAlmostEqual(
                    metric["bits"], data["bits_" + k].mean(dtype=float), places=6
                )
        rules = json.loads((f / "rulebook.json").read_text())
        for i, r in enumerate(RADII):
            best = rules[str(r)][0]
            key = np.array(best["rule"]) @ PLACE
            self.assertEqual(best["matches"], self.g.tables[i, key])
            for name in ["hit", "miss"]:
                if name in best:
                    actual = self.g.group[np.array(best[name]["code"])[:, 3]]
                    self.assertEqual((actual == best["rule"]).all(), name == "hit")

    def test_formula_replay(self):
        atoms = {p: normalize(a[None])[0] for p, a in library()}
        for pattern, row in zip(
            self.m.book, json.loads((ROOT / "run/rules.json").read_text()), strict=True
        ):
            pred = row["offset"] + row["gain"] * atoms[tuple(row["form"])]
            self.assertAlmostEqual(
                1 - np.mean((pred - pattern) ** 2), row["fit"], places=5
            )
