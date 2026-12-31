"""Recheck all forecasts and resampling without evaluation masks or photos."""

import unittest

import numpy as np
import orjson

from discovery.review import SET

from .propose import (
    ARCHIVE,
    METHODS,
    PANELS,
    ROOT,
    affinity,
    describe,
    distance,
    expand,
    references,
    scores,
)
from .score import ranking, summarize


class TestReach(unittest.TestCase):
    def test_reference_provenance(self):
        table = orjson.loads((ROOT / "references.json").read_bytes())
        with np.load(ROOT / "memory.npz") as f:
            ids, words, codes = f["ids"], f["names"], f["codes"]
        self.assertEqual(len(ids) + len(table["omitted"]), 3052)
        self.assertEqual(codes.shape, (len(ids), 2, 16, 21))
        self.assertEqual(len(ids), len(set(zip(ids, words, strict=True))))
        self.assertEqual(references(ids, words), table["terms"])
        self.assertEqual(set(table["terms"]), set(SET["words"]) | set(SET["lessons"]))
        for w, refs in table["terms"].items():
            self.assertNotEqual(w, refs["rival"])
            self.assertEqual(len(refs["word"]), len(refs["exchange"]))
            self.assertLessEqual(len(refs["word"]), 8)
            for key, term in (("word", w), ("exchange", refs["rival"])):
                selected = refs[key]
                self.assertTrue((words[selected] == term).all())
                source = set(ids[selected])
                self.assertEqual(len(source), len(selected))
                if term in SET["lessons"]:
                    self.assertTrue(source <= set(SET["lessons"][term]))
                else:
                    self.assertTrue(source <= set(SET["train"]))

    def test_ranking(self):
        rng = np.random.default_rng(910)
        for scale in (1, 2, 4, 7, 18):
            for _ in range(20):
                x = rng.integers(-2, 3, size=(6, 5, 7), dtype="i2")
                x[:, 1, 2] = 32767
                x[:, 3, 2] = -32768
                group = rng.integers(scale, size=(5, 7))
                labels = rng.integers(0, 3, size=(5, 7))
                pos, neg = labels == 1, labels == 2
                result = ranking(x, pos, neg, group)
                a, b = np.where(group[pos, None] == group[neg][None, :])
                if len(a) == 0:
                    self.assertIsNone(result)
                else:
                    first = x[:, pos][:, a]
                    second = x[:, neg][:, b]
                    expected = ((first > second) + 0.5 * (first == second)).mean(1)
                    self.assertEqual(result[0], len(a))
                    np.testing.assert_array_equal(result[1], expected)

    def test_edits(self):
        rng = np.random.default_rng(321)
        rgb = rng.integers(0, 255, size=(60, 87, 3), dtype=np.uint8)
        x = describe(rgb)
        self.assertEqual(x.shape, (32, 32, 21))
        bank = x.reshape(-1, 2, 16, 21)
        refs = {"exchange": [1, 3], "word": [7, 9]}
        test = np.zeros((32, 32), bool)
        test[6:12, 17:29] = True
        field = scores(x, test, refs, bank)
        invert = affinity(x, bank[refs["word"], ::-1])
        np.testing.assert_array_equal(field[3], np.rint(-15000 * invert))
        for mask in (test, ~test, np.ones_like(test), np.zeros_like(test)):
            candidate = expand(mask, field)
            expected = min((~mask).sum(), max(1, (mask.sum() + 4) // 5))
            self.assertTrue((candidate.sum((1, 2)) == expected).all())
            self.assertFalse((candidate & mask).any())
        self.assertTrue((expand(np.zeros_like(test), field)[:, 0, :].sum(1) <= 1).all())

    def test_replay(self):
        seen = set(SET["train"]) | {k for ids in SET["lessons"].values() for k in ids}
        for split in PANELS:
            file = split + ".npz"
            with np.load(ROOT / file) as f, np.load(ARCHIVE / file) as archive:
                for key in ("ids", "names"):
                    np.testing.assert_array_equal(f[key], archive[key])
                self.assertEqual(f["methods"].tolist(), METHODS)
                self.assertFalse(seen.intersection(f["ids"]))
                seen.update(f["ids"])
                old = np.unpackbits(archive["fields"][:, 0], axis=-1).astype(bool)
                adds = np.unpackbits(f["added"], axis=-1).astype(bool)
                fields = f["evidence"]
            for m, chosen, heat in zip(old, adds, fields, strict=True):
                d = np.rint(-distance(m) / 46 * 15000).astype("i2")
                pred = expand(m, np.concatenate([d[None], heat]))
                np.testing.assert_array_equal(chosen, pred)
                self.assertFalse((m & chosen).any())
                self.assertTrue(
                    (
                        chosen.sum((1, 2))
                        == min(int((~m).sum()), max(1, (int(m.sum()) + 4) // 5))
                    ).all()
                )

    def test_scores(self):
        for split in PANELS:
            rows = orjson.loads((ROOT / (split + "-matches.json")).read_bytes())
            reference = orjson.loads((ARCHIVE / (split + "-matches.json")).read_bytes())
            for a, b in zip(rows, reference, strict=True):
                self.assertEqual(a[:3], b[:3])
                self.assertEqual(a[5][0][0], b[4][0][0])
            d = orjson.loads((ROOT / (split + "-scores.json")).read_bytes())
            self.assertEqual(len(rows) + d["unmatched"], d["queries"])
            for k, v in summarize(rows).items():
                self.assertEqual(d[k], v)
