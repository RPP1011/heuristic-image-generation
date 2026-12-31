"""Data isolation, shared parameters, manual intervention and all archive checks."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from affinity.generate import ROOT as OLD
from affinity.generate import read_vocabulary, translate
from discovery.geometry import basis, body, component, decode, edit, scene
from discovery.review import SET, tasks
from discovery.tiles import tile_grid

from . import fixed, generate, light
from .lightsolve import fit as lightfit
from .solve import fit

ROOT = generate.ROOT


def read(name, root=ROOT):
    return json.loads((root / name).read_text())


def manual():
    return scene(
        [body(0, 0, []), body(72, 78, [component(1, 0, 0, 54, 42, 0, [3, 7, 9])])]
    )


class Gestures(unittest.TestCase):
    def test_isolation(self):
        allowed = set(SET["train"])
        held = set(read("split.json")["test_ids"])
        self.assertEqual(len(held), 2932)
        for other in [
            allowed,
            set().union(*SET["lessons"].values()),
            set(read("split.json", OLD)["test_ids"]),
            set(read("split.json", Path("run/contours"))["test_ids"]),
        ]:
            self.assertFalse(held & other)
        counts = read("fit-counts.json")
        self.assertLessEqual(set(counts), allowed)
        self.assertEqual(sum(counts.values()), 668)
        self.assertEqual(
            sum(v > 0 for v in counts.values()), read("moments.json")["photos"]
        )
        self.assertEqual(fit(read("moments.json")), read("weights.json"))
        m = np.array(read("moments.json")["moment"])
        x = m[:-1, :-1]
        coef = np.linalg.solve(x + np.diag(0.21 * np.diag(x) + 1.0e-5), m[:-1, -1])
        self.assertEqual(np.rint(coef * 4096).tolist(), read("weights.json")["weights"])
        self.assertEqual(
            lightfit(read("moments.json", light.ROOT)), read("weights.json", light.ROOT)
        )
        self.assertLessEqual(set(read("fit-counts.json", light.ROOT)), allowed)

    def test_lesson_boundary(self):
        for model in [generate, fixed]:
            before = read("retention.json", model.ROOT)
            self.assertEqual(before["before"], before["after"])
            for name, digest in before["before"].items():
                self.assertEqual(
                    hashlib.sha256(Path(name).read_bytes()).hexdigest(), digest
                )
            for phase in ["base", "lessons"]:
                permitted = (
                    set(SET["words"]) if phase == "base" else set(SET["lessons"])
                )
                rows = read(phase + "-sources.json", model.ROOT)
                self.assertEqual(set(rows), permitted)
                old = read(phase + "-sources.json", OLD)
                for word, batches in rows.items():
                    ids = (
                        set(SET["train"])
                        if phase == "base"
                        else set(SET["lessons"][word])
                    )
                    for i, m in enumerate(batches):
                        self.assertEqual(len(set(m["sources"])), 3)
                        self.assertLessEqual(set(m["sources"]), ids)
                        self.assertTrue(0 < m["min_weight"] <= m["max_weight"] < 1)
                        if model == fixed:
                            for k in ["sources", "mirror"]:
                                self.assertEqual(m[k], old[word][i][k])
            self.assertEqual(set(read_vocabulary(model.ROOT, False)), set(SET["words"]))
            self.assertEqual(len(read_vocabulary(model.ROOT, True)), 80)

    def test_surface(self):
        z = manual()
        raw = decode(z)
        np.testing.assert_array_equal(raw, decode({**z, "surface": [0, 0]}))
        z["surface"] = [-2020, -611]
        before = decode(z)
        after = decode(edit(z, "parent", 1, 0, x=104))
        self.assertLess(int(before[101, 72, 0]), int(after[101, 72, 0]))
        self.assertGreater(int(before[101, 104, 0]), int(after[101, 104, 0]))
        np.testing.assert_array_equal(before[100:115, 52:90], after[100:115, 84:122])
        with self.assertRaises(ValueError):
            decode({**z, "surface": [0, 8192]})

    def test_tiles(self):
        bank = basis()[0]
        z = generate.plan("boat", 23)
        a = np.full((256, 256, 3), z["background"], "f")
        self.assertTrue(tile_grid(a, z["groups"][0], {}, bank))
        self.assertFalse(tile_grid(a, z["groups"][0], {"7": {"angle": 0}}, bank))
        for k, v in (
            ("opacity", 21),
            ("angle", 20),
            ("width", 7),
            ("y", 20),
            ("warp", [[1, 1]] * 4),
        ):
            changed = edit(z, "one", 0, 0, **{k: v})
            self.assertFalse(tile_grid(a, changed["groups"][0], {}, bank))

    def test_proposals(self):
        with np.load(ROOT / "proposals.npz") as f:
            keys = list(zip(f["ids"], f["names"], strict=True))
            held = set(read("split.json")["test_ids"])
            self.assertLessEqual(set(f["ids"]), held)
            self.assertEqual(len(set(keys)), len(keys))
            self.assertEqual(f["scores"].shape, (len(keys), 10))
            self.assertEqual(
                f["methods"].tolist(), read("localization.json")["methods"]
            )
            self.assertEqual(f["fields"].shape, (len(keys), 7, 32, 4))
            self.assertTrue(np.isfinite(f["scores"]).all())
            self.assertEqual(set(f["ids"]), set(read("test-counts.json", light.ROOT)))
            self.assertEqual(len(keys), sum(read("tails.json")["choices"].values()))

    def test_replay(self):
        jobs = tasks()
        self.assertEqual(len(jobs), 520)
        for model in (generate, light, fixed):
            manifest = read("manifest.json", model.ROOT)
            self.assertEqual(manifest.keys(), jobs.keys())
            with ZipFile(model.ROOT / "images.zip") as arc:
                self.assertEqual(len(arc.namelist()), 520)
                for k in jobs:
                    self.assertEqual(
                        hashlib.sha256(arc.read(k + ".png")).hexdigest(),
                        manifest[k]["sha256"],
                    )
                for kind in ["base", "novel", "pair"]:
                    k = next(k for k, item in jobs.items() if item[0] == kind)
                    _, words, seed = jobs[k]
                    z = model.plan(" ".join(words), seed)
                    if model == light:
                        self.assertEqual(
                            {
                                **generate.plan(" ".join(words), seed),
                                "surface": list(light.parameters()),
                            },
                            z,
                        )
                    if kind == "base":
                        self.assertEqual(z, model.plan(" ".join(words), seed, False))
                    np.testing.assert_array_equal(
                        decode(z),
                        np.array(Image.open(io.BytesIO(arc.read(k + ".png")))),
                    )
            outcomes = read("reference-results.json", model.ROOT)
            self.assertEqual(len(outcomes), 32)
            self.assertTrue(all("unsupported" in q for q in outcomes))
        edits = read("edits.json")
        self.assertEqual(edits.keys(), jobs.keys())
        with ZipFile(ROOT / "edited.zip") as arc:
            self.assertEqual(len(arc.namelist()), 520)
            self.assertIsNone(arc.testzip())
            for k in ("p000", "p004", "p519"):
                _, words, seed = jobs[k]
                z = generate.plan(" ".join(words), seed)
                moved = translate(z, 1, edits[k]["index"], 8, -6)
                np.testing.assert_array_equal(
                    decode(moved),
                    np.array(Image.open(io.BytesIO(arc.read(k + ".png")))),
                )


if __name__ == "__main__":
    unittest.main()
