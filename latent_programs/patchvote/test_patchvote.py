"""Verify memory exclusion, arithmetic, predictions, geometry and release contents."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from claims.data import PANELS
from discovery.review import SET
from integrity.score import read
from integrity.test_integrity import StudyChecks

from . import bundle, extent_check, features, fit, means, paint, score, shape, vote
from .data import PANEL, ROOT
from .features import BASE, WORDS
from .render import NAMES


class TestPatchvote(StudyChecks, unittest.TestCase):
    roots = (ROOT,)
    fit, paint, shape, labels = fit, paint, shape, NAMES

    def test_features_and_vote(self):
        y, x = np.indices((60, 80))
        rgb = np.stack((x * 3, y * 4, (x + y) % 50), axis=-1).astype("u1")
        a = features.describe(rgb, np.array([0.2, 0.3]))
        b = features.describe(rgb, np.array([0.8, 0.6]))
        self.assertEqual(list(map(len, a)), [360, 256, 54])
        for first, second in zip(a, b, strict=True):
            self.assertFalse(np.array_equal(first, second))
        np.testing.assert_allclose(
            vote.vote(np.array([[1, 3, 2, 4, 0, -1], [5] * 6])),
            [[1.5, 4, 3], [5, 5, 5]],
        )
        np.testing.assert_allclose(vote.vote(np.array([[2, 4]])), [[3, 4, 10 / 3]])
        np.testing.assert_array_equal(vote.vote(np.empty((5, 0))), np.zeros((5, 3)))
        bank = vote.load("sources")
        with self.assertRaises(AssertionError):
            vote.compare(bank, vote.subset(bank, [0]), WORDS)
        for group in vote.design(bank, bank, np.isin(bank["words"], WORDS[:BASE])):
            np.testing.assert_allclose(np.linalg.norm(group, axis=1), 1, atol=1e-6)

    def test_folds(self):
        d = vote.load("sources")
        keys = list(zip(d["ids"], d["words"], strict=True))
        self.assertEqual(len(set(keys)), 3052)
        self.assertTrue(
            np.array_equal(d["folds"], [features.fold(u) for u in d["ids"]])
        )
        old = np.isin(d["words"], WORDS[:BASE])
        self.assertEqual(old.sum(), 2924)
        self.assertTrue(set(d["ids"][old]) <= set(SET["train"]))
        self.assertFalse(set(d["ids"][old]) & set(d["ids"][~old]))
        counts = read(ROOT / "counts.json")
        self.assertEqual(len(counts), 133)
        for w in WORDS[BASE:]:
            self.assertEqual(set(d["ids"][d["words"] == w]), set(SET["lessons"][w]))
        with np.load(ROOT / "specificity.npz") as f:
            for name in ["ids", "words", "folds"]:
                np.testing.assert_array_equal(f[name], d[name])
            self.assertTrue(np.isfinite(f["own"]).all())
            self.assertTrue((abs(f["margin"]) <= 2.5).all())
            margins = dict(zip(keys, f["margin"], strict=True))
            for name, (n, nums) in counts.items():
                if name.isdecimal():
                    test = old & (d["folds"] == int(name))
                    train = old & ~test
                    words = WORDS[:BASE]
                else:
                    test = np.arange(len(old)) == int(name.split("-")[1])
                    w = d["words"][test][0]
                    train = old | ((d["words"] == w) & ~test)
                    words = [*WORDS[:BASE], w]
                    self.assertEqual(nums[-1], 7)
                self.assertFalse(set(d["ids"][test]) & set(d["ids"][train]))
                self.assertEqual(n, test.sum())
                self.assertGreater(min(nums), 0)
                self.assertEqual(nums, [np.sum(d["words"][train] == w) for w in words])
                if name in {"0", "1", "2", "3", "4"} or name == "lesson-" + str(
                    np.flatnonzero(~old)[0]
                ):
                    ix = np.flatnonzero(test)[:3]
                    out, _ = vote.compare(
                        vote.subset(d, train), vote.subset(d, ix), words
                    )
                    np.testing.assert_allclose(
                        f["own"][ix],
                        np.stack(
                            [
                                v[words.index(w)]
                                for v, w in zip(out, d["words"][ix], strict=True)
                            ]
                        ),
                        atol=1e-6,
                    )
        for phase in ("base", "lessons"):
            for w, poses in read(ROOT / (phase + "-sources.json")).items():
                for p in poses:
                    for uid, v, s in zip(
                        p["sources"], p["evidence"], p["scores"], strict=True
                    ):
                        self.assertEqual(v["margin"], margins[uid, w])
                        self.assertEqual(s, v["previous"] + fit.STRENGTH * v["margin"])

    def test_assignment(self):
        ids = set(SET["train"]) | set(vote.load("sources")["ids"])
        fresh = set(read(ROOT / "split.json")["test_ids"])
        self.assertEqual(len(fresh), 2932)
        self.assertFalse(fresh & ids)
        for name in [*PANELS, PANEL]:
            with np.load(ROOT / (name + "-votes.npz")) as f:
                query = set(f["ids"])
                self.assertFalse(ids & query)
                ids.update(query)
                if name == PANEL:
                    self.assertTrue(query <= fresh)
                    self.assertEqual(len(query), 981)
                    self.assertEqual(len(f["words"]), 2497)
                else:
                    self.assertFalse(query & fresh)
            rows = list(score.rows(name))
            self.assertEqual(rows, read(ROOT / (name + "-pairs.json")))
            self.assertEqual(
                score.summarize(rows), read(ROOT / (name + "-scores.json"))
            )

    def test_means(self):
        d = vote.load("sources")
        with np.load(ROOT / "means.npz") as f:
            for k, v in means.summarize(d).items():
                np.testing.assert_array_equal(f[k], v)
            z = vote.subset(d, np.arange(19))
            out = means.score(f, z)
            original = np.isin(d["words"], WORDS[:BASE])
            x = vote.design(d, d, original)
            y = vote.design(d, z, original)
            sim = sum(a @ b.T for a, b in zip(y[:3], x[:3], strict=True)) / 3
            expected = np.column_stack([sim[:, d["words"] == w].mean(1) for w in WORDS])
            np.testing.assert_allclose(out, expected, atol=1e-6)

    def test_outside(self):
        picks = read(ROOT / "selected.json")
        self.assertEqual(picks["quarter"], extent_check.best(extent_check.priorities()))
        self.assertEqual(picks["leaders"], extent_check.leaders())
        self.assertEqual(
            extent_check.analyze(picks, read(ROOT / "outside-rows.json")),
            read(ROOT / "outside.json"),
        )
        t = np.ones((32, 32), bool)
        v = extent_check.measure((16, 16), t, t)
        self.assertEqual(v, [1, 1, 1, 1, 1, 0, 0])

    def test_release(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.zip"
            bundle.pack(path)
            with ZipFile(path) as f:
                self.assertIsNone(f.testzip())
                for name in ("claims", "integrity", "integrity/shift", "patchvote"):
                    self.assertIn("run/" + name + "/base.npz", f.namelist())
                forbidden = (
                    ".png",
                    ".jpg",
                    ".zip",
                    "features.npz",
                    "votes.npz",
                    "maps.json",
                    "evaluation.json",
                    "-rows.json",
                    "specificity.npz",
                )
                self.assertFalse(any(k.endswith(forbidden) for k in f.namelist()))
