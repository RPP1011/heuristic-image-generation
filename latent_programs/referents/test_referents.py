"""Reproduction checks on published numbers, programs and output archives."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from affinity.generate import translate
from discovery.geometry import decode, edit
from discovery.review import SET, tasks
from gestures.solve import fit
from seams.test_seams import manual

from . import direct, fixed, generate
from .generate import ROOT


def read(path):
    return json.loads(path.read_text())


class TestReferents(unittest.TestCase):
    def test_splits(self):
        train = set(SET["train"])
        used = train | set().union(*SET["lessons"].values())
        for stage in ["contours", "affinity", "gestures", "seams", "referents"]:
            ids = set(read(Path("run") / stage / "split.json")["test_ids"])
            self.assertFalse(ids & used)
            used |= ids
        self.assertLessEqual(read(ROOT / "counts.json").keys(), train)
        self.assertEqual(fit(read(ROOT / "moments.json")), read(ROOT / "weights.json"))
        with np.load(ROOT / "proposals.npz") as f:
            self.assertLessEqual(set(f["ids"]), ids)
            count = len(f["names"])
            self.assertEqual(len(set(zip(f["ids"], f["names"], strict=True))), count)
            self.assertEqual(f["fields"].shape, (count, 6, 32, 4))
            self.assertEqual(f["speech"].shape, (count, 2))
            self.assertTrue(np.isfinite(f["speech"]).all())
            doc = read(ROOT / "localization.json")
            self.assertEqual(doc["proposed"], count)
            self.assertEqual(doc["methods"], f["methods"].tolist())
            self.assertEqual(len(read(ROOT / "matches.json")), doc["all"]["pairs"])

    def test_modes(self):
        before = read(ROOT / "retention.json")
        self.assertEqual(before["before"], before["after"])
        for path, digest in before["before"].items():
            self.assertEqual(
                hashlib.sha256(Path(path).read_bytes()).hexdigest(), digest
            )
        for phase, name in [("fit", "base"), ("lessons", "lessons")]:
            mentions = read(ROOT / (phase + "-mentions.json"))
            visits = read(ROOT / (phase + "-scores.json"))
            baseline = read(Path("run/seams") / (name + "-sources.json"))
            self.assertEqual(set(baseline), set(visits))
            with np.load(ROOT / (phase + "-evidence.npz")) as totals:
                self.assertEqual(set(mentions), set(totals))
                for w, rows in mentions.items():
                    self.assertEqual(len(rows), totals[w][0])
                    if name == "lessons":
                        self.assertEqual(set(rows), set(SET["lessons"][w]))
                        self.assertEqual(len(rows), 8)
                    else:
                        self.assertLessEqual(set(rows), set(SET["train"]))
                    for uid, values in visits[w].items():
                        self.assertEqual(values[:2], rows[uid])
            for module in (generate, fixed):
                sources = read(module.ROOT / (name + "-sources.json"))
                self.assertEqual(set(sources), set(baseline))
                self.assertEqual(set(module.vocabulary(False)), set(SET["words"]))
                for word, modes in sources.items():
                    for old, m in zip(baseline[word], modes, strict=True):
                        self.assertEqual(len(set(m["sources"])), 3)
                        self.assertLessEqual(set(m["sources"]), visits[word].keys())
                        self.assertTrue(0 < m["min_weight"] <= m["max_weight"] < 1)
                        if module == fixed:
                            for field in ["sources", "mirror"]:
                                self.assertEqual(m[field], old[field])

    def test_manual(self):
        z = manual()
        a = decode(z)
        changed = edit(z, "one", 1, 0, x=-17, width=20, angle=16)
        b = decode(changed)
        self.assertEqual(changed["groups"][1]["parts"][1], z["groups"][1]["parts"][1])
        self.assertTrue((a != b).any())
        np.testing.assert_array_equal(a[:, 65:], b[:, 65:])

    def test_archives(self):
        jobs = tasks()
        self.assertEqual(len(jobs), 520)
        for module in [fixed, generate]:
            root = module.ROOT
            manifest = read(root / "manifest.json")
            records = read(root / "edits.json")
            self.assertEqual(records.keys(), jobs.keys())
            self.assertEqual(manifest.keys(), jobs.keys())
            self.assertEqual(len(read(root / "resemblance.json")["subjects"]), 720)
            attempts = read(root / "reference-results.json")
            self.assertEqual(len(attempts), 32)
            self.assertTrue(all("unsupported" in x for x in attempts))
            with (
                ZipFile(root / "images.zip") as arc,
                ZipFile(root / "edited.zip") as moved,
            ):
                self.assertIsNone(moved.testzip())
                self.assertEqual(arc.namelist(), moved.namelist())
                self.assertEqual(len(arc.namelist()), 520)
                for key in jobs:
                    self.assertEqual(
                        hashlib.sha256(arc.read(key + ".png")).hexdigest(),
                        manifest[key]["sha256"],
                    )
                for kind in ["base", "novel", "pair"]:
                    key = next(k for k, v in jobs.items() if v[0] == kind)
                    _, terms, seed = jobs[key]
                    args = (" ".join(terms), seed)
                    z = module.plan(*args)
                    if kind == "base":
                        self.assertEqual(z, module.plan(*args, lessons=False))
                    if module == generate:
                        self.assertEqual(direct.plan(*args), {**z, "readout": "rgb8"})
                    after = translate(z, 1, records[key]["index"], 8, -6)
                    for state, source in [(z, arc), (after, moved)]:
                        np.testing.assert_array_equal(
                            decode(state),
                            np.array(Image.open(io.BytesIO(source.read(key + ".png")))),
                        )
