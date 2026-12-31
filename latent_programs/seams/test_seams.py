"""Offline tests with published weights. No source photos or polygon archives."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from affinity.generate import ROOT as OLD
from affinity.generate import translate
from affinity.solve import fit
from discovery.geometry import body, component, decode, edit, raster, scene
from discovery.review import SET, tasks

from . import aligned, direct, generate
from .landmarks import locate

ROOT = generate.ROOT
A = aligned.ROOT


def read(p):
    return json.loads(p.read_text())


def manual():
    item = component(3, 0, 0, 25, 31, 0, [20, 8, 14], gain=(3, 6, 1))
    other = component(4, 46, 0, 22, 17, 12, [8, 16, 7])
    group = body(40, 60, [item, other])
    group["regions"] = [1, 2]
    return {**scene([body(0, 0, []), group], 128), "readout": "rgb8"}


class TestSeams(unittest.TestCase):
    def test_no_training_leak(self):
        fit_ids = set(SET["train"])
        lesson_ids = set().union(*SET["lessons"].values())
        used = fit_ids | lesson_ids
        for stage in ["contours", "affinity", "gestures", "seams"]:
            trial = set(read(Path("run") / stage / "split.json")["test_ids"])
            self.assertFalse(used & trial)
            used |= trial
        with np.load(direct.ROOT / "ceiling.npz") as f:
            sample = set(f["ids"])
            self.assertEqual(len(sample), 120)
            self.assertFalse(used & sample)
            for key in ("validation", "ceiling", "filter/reconstruction"):
                self.assertFalse(sample & set(np.load(f"run/quality/{key}.npz")["ids"]))
        counts = read(A / "fit-counts.json")
        test = read(A / "tracks.json")["clips"]
        self.assertFalse(counts.keys() & test.keys())
        self.assertEqual((len(counts), len(test)), (32, 32))
        self.assertEqual(fit(read(A / "moments.json")), read(A / "weights.json"))

    def test_proposals(self):
        with np.load(ROOT / "proposals.npz") as f:
            keys = list(zip(f["ids"], f["names"], strict=True))
            self.assertEqual(len(set(keys)), len(keys))
            self.assertEqual(set(f["names"]), set(SET["words"]) | set(SET["lessons"]))
            self.assertLessEqual(
                set(f["ids"]), set(read(ROOT / "split.json")["test_ids"])
            )
            self.assertEqual(f["fields"].shape, (len(keys), 6, 32, 4))
            results = read(ROOT / "localization.json")
            self.assertEqual(f["methods"].tolist(), results["methods"])
            self.assertEqual(f["fallback"].sum(), results["fallback_proposed"])
            self.assertEqual(len(read(ROOT / "matches.json")), results["all"]["pairs"])

    def test_representation(self):
        for p in (ROOT, A):
            before = read(p / "retention.json")
            self.assertEqual(before["before"], before["after"])
            for s, h in before["before"].items():
                self.assertEqual(hashlib.sha256(Path(s).read_bytes()).hexdigest(), h)
            for phase in ["base", "lessons"]:
                doc = read(p / (phase + "-sources.json"))
                old = read(OLD / (phase + "-sources.json"))
                self.assertEqual(doc.keys(), old.keys())
                for word, rows in doc.items():
                    allowed = set(
                        SET["train"] if phase == "base" else SET["lessons"][word]
                    )
                    for src, m in zip(old[word], rows, strict=True):
                        for k in ("sources", "mirror"):
                            self.assertEqual(src[k], m[k])
                        self.assertEqual(len(set(m["sources"])), 3)
                        self.assertLessEqual(set(m["sources"]), allowed)
                        self.assertTrue(0 < m["min_weight"] <= m["max_weight"] < 1)
                        if p == A:
                            self.assertLessEqual(
                                m["correspondence"]["maximum"], 9.00001
                            )
        for model in [generate, aligned]:
            self.assertEqual(set(model.vocabulary(False)), set(SET["words"]))

    def test_manual(self):
        z = manual()
        original = decode(z)
        np.testing.assert_array_equal(original, raster(z).round().astype("uint8"))
        changed = edit(z, "one", 1, 0, x=-17, width=20, angle=16)
        self.assertEqual(changed["groups"][1]["parts"][1], z["groups"][1]["parts"][1])
        after = decode(changed)
        self.assertTrue((original != after).any())
        np.testing.assert_array_equal(original[:, 65:], after[:, 65:])
        with self.assertRaises(ValueError):
            decode({**z, "readout": "other"})

    def test_location(self):
        grid = np.array([[0, 0], [40, 49], [63, 63], [44, 11]])
        im = np.random.default_rng(90).normal(130, 40, (64, 64)).astype("f")
        recovered = locate(
            im, im, grid, grid + np.array([[2, 2], [-4, 2], [-2, -2], [8, 2]])
        )
        np.testing.assert_array_equal(recovered, grid)

    def test_all_outputs(self):
        suite = tasks()
        self.assertEqual(len(suite), 520)
        for model in (generate, aligned, direct):
            root = model.ROOT
            manifest = read(root / "manifest.json")
            self.assertEqual(suite.keys(), manifest.keys())
            with ZipFile(root / "images.zip") as arc:
                self.assertEqual(len(arc.namelist()), len(suite))
                for k in suite:
                    raw = arc.read(k + ".png")
                    self.assertEqual(
                        hashlib.sha256(raw).hexdigest(), manifest[k]["sha256"]
                    )
                for kind in ["base", "novel", "pair"]:
                    key = next(k for k, v in suite.items() if v[0] == kind)
                    _, words, seed = suite[key]
                    args = [" ".join(words), seed]
                    z = model.plan(*args)
                    if kind == "base":
                        self.assertEqual(z, model.plan(*args, lessons=False))
                    if model == direct:
                        self.assertEqual(z, {**aligned.plan(*args), "readout": "rgb8"})
                    np.testing.assert_array_equal(
                        decode(z),
                        np.array(Image.open(io.BytesIO(arc.read(key + ".png")))),
                    )
            attempts = read(root / "reference-results.json")
            self.assertEqual(len(attempts), 32)
            self.assertTrue(all("unsupported" in r for r in attempts))

    def test_edits(self):
        suite = tasks()
        for model in (generate, aligned):
            doc = read(model.ROOT / "edits.json")
            self.assertEqual(suite.keys(), doc.keys())
            with ZipFile(model.ROOT / "edited.zip") as arc:
                self.assertEqual(len(arc.namelist()), len(suite))
                self.assertIsNone(arc.testzip())
                for k in ["p000", "p004", "p519"]:
                    _, words, seed = suite[k]
                    z = model.plan(" ".join(words), seed)
                    changed = translate(z, 1, doc[k]["index"], 8, -6)
                    np.testing.assert_array_equal(
                        decode(changed),
                        np.array(Image.open(io.BytesIO(arc.read(k + ".png")))),
                    )


if __name__ == "__main__":
    unittest.main()
