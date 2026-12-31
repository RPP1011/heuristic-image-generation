"""Reproduce coefficients and decisions with public result files, without a photo cache."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from discovery.geometry import decode, edit
from discovery.review import SET, tasks
from referents import generate as original
from seams.test_seams import manual

from . import fixed, generate
from .bundle import pack
from .data import EARLIER, FIXED, ROOT
from .features import DIM, features
from .lesson_report import breakdown
from .points import assign, summary
from .render import summarize
from .response import METHODS, directions, unpointed, upscale, weights
from .score import auc, report
from .solve import fit
from .studio import programs


def read(p):
    return json.loads(p.read_text())


class Recurrence(unittest.TestCase):
    def test_split(self):
        ids = set(read(ROOT / "split.json")["test_ids"])
        self.assertEqual(len(ids), 2932)
        self.assertFalse(ids.intersection(SET["train"]))
        for group in SET["lessons"].values():
            self.assertFalse(ids.intersection(group))
            self.assertEqual(len(group), 8)
        for prior in EARLIER:
            self.assertFalse(
                ids.intersection(read(Path("run", prior, "split.json"))["test_ids"])
            )
        for w, t in read(ROOT / "lessons-scores.json").items():
            self.assertEqual(set(t), set(SET["lessons"][w]))
        self.assertEqual(set(read(ROOT / "fit.json")), set(SET["words"]))
        self.assertEqual(set(read(ROOT / "lessons.json")), set(SET["lessons"]))
        for file, sha in read(ROOT / "retention.json").items():
            self.assertEqual(hashlib.sha256(Path(file).read_bytes()).hexdigest(), sha)

    def test_fit(self):
        m = read(ROOT / "moments.json")
        self.assertEqual(fit(m), read(ROOT / "weights.json"))
        p, mean = weights()
        a = np.zeros((DIM, DIM))
        a[np.triu_indices(DIM)] = np.array(m["cov"]) / 2**24
        a += np.triu(a, 1).T
        a[np.diag_indices(DIM)] += 0.28 * np.maximum(a.diagonal(), 1e-4)
        np.testing.assert_allclose(np.linalg.inv(a), p, atol=1 / 65536, rtol=0)
        beta = directions(SET["words"][0], "fit")
        np.testing.assert_allclose(mean @ p, beta[0], rtol=1e-6)

    def test_rgb_only(self):
        cv2.setNumThreads(1)
        rgb = np.random.default_rng(3109).integers(
            256, size=(78, 128, 3), dtype="uint8"
        )
        x = features(rgb)
        self.assertEqual(x.shape, (20, 32, DIM))
        np.testing.assert_allclose(x.mean((0, 1)), 0, atol=2e-6)
        a, b = sorted(SET["words"])[:2]
        left, right = [unpointed(x, w, "fit") for w in (a, b)]
        np.testing.assert_array_equal(left[..., 0], right[..., 0])
        np.testing.assert_array_equal(left[..., 1], right[..., 2])
        self.assertEqual(upscale(left, rgb.shape[:2]).shape, (78, 128, 3))
        self.assertTrue(np.isfinite(features(np.zeros_like(rgb))).all())

    def test_scores(self):
        v = np.array([1, 0, 1, 2])
        choose = np.array([True, False, True, False])
        self.assertEqual(auc(v, choose, ~choose), 0.5)
        self.assertEqual(auc(v, choose, ~choose & (v < 2)), 1.0)
        a = np.array([[0, 0], [4, 1], [2, 0]])
        self.assertEqual(
            assign(a, -a, np.array([0, 1]), np.array([1, 0])), [0.5, 0.0, 0.0]
        )
        rows = read(ROOT / "matches.json")
        expected = read(ROOT / "results.json")
        for k, value in report(rows).items():
            self.assertEqual(value, expected[k])
        self.assertEqual(
            summary(read(ROOT / "pairs.json"), set(SET["lessons"])),
            read(ROOT / "points.json"),
        )
        with np.load(ROOT / "proposals.npz") as d:
            self.assertEqual(d["methods"].tolist(), METHODS)
            ids = d["ids"].tolist()
            self.assertEqual(len(ids), expected["proposed"])
            self.assertTrue(set(ids) <= set(read(ROOT / "split.json")["test_ids"]))
            self.assertEqual(d["heat"].shape, (len(ids), 3, 32, 32))
            self.assertEqual(d["fields"].shape, (len(ids), 4, 32, 4))
            common = {}
            for k, field in zip(ids, d["heat"][:, 0], strict=True):
                self.assertTrue(np.array_equal(common.setdefault(k, field), field))

    def test_breakdown(self):
        table = breakdown(read(ROOT / "pairs.json"), SET["lessons"])
        self.assertEqual(table, read(ROOT / "by-lesson.json"))
        self.assertEqual(list(table), list(SET["lessons"]))
        panels = read(ROOT / "points.json")["panels"]
        self.assertEqual(
            sum(v["pairs"] for v in table.values()),
            panels["any_lesson"]["pairs"] + panels["both_lessons"]["pairs"],
        )
        for record in table.values():
            self.assertGreater(record["photos"], 0)
            self.assertEqual(record["means"][0], [0.5] * 3)

    def test_groups(self):
        for name in ["base", "lessons"]:
            a, b, c = [
                read(m.ROOT / (name + "-sources.json"))
                for m in (original, fixed, generate)
            ]
            self.assertEqual(set(a), set(b))
            self.assertEqual(set(b), set(c))
            for w in a:
                for old, same, new in zip(a[w], b[w], c[w], strict=True):
                    for key in ("sources", "mirror"):
                        self.assertEqual(old[key], same[key])
                    for rec in [same, new]:
                        self.assertEqual(len(set(rec["sources"])), 3)
                        self.assertGreater(rec["min_weight"], 0)
                        self.assertLess(rec["max_weight"], 1)
                        allowed = SET["train"] if name == "base" else SET["lessons"][w]
                        self.assertTrue(set(rec["sources"]) <= set(allowed))
        self.assertEqual(
            summarize(read(ROOT / "geometry-rows.json")), read(ROOT / "geometry.json")
        )

    def test_archives_and_editor(self):
        suite = tasks()
        for folder in [ROOT, FIXED]:
            manifest = read(folder / "manifest.json")
            self.assertEqual(set(manifest), set(suite))
            with ZipFile(folder / "images.zip") as arch:
                self.assertEqual(len(arch.namelist()), 520)
                for k, record in manifest.items():
                    self.assertEqual(
                        hashlib.sha256(arch.read(k + ".png")).hexdigest(),
                        record["sha256"],
                    )
            attempts = read(folder / "reference-results.json")
            self.assertEqual(len(attempts), 32)
            self.assertTrue(all("unsupported" in r for r in attempts))
        z = manual()
        changed = edit(z, "one", 1, 0, x=-6, width=18)
        diff = np.any(decode(z) != decode(changed), axis=-1)
        self.assertTrue(diff.any() and not diff[:, 65:].any())
        prompt = "boat above cat"
        states = programs(prompt, 23)
        reverse = programs("boat below cat", 23)
        for first, second in zip(states, reverse, strict=True):
            for a, b in zip(first["groups"], second["groups"], strict=True):
                self.assertEqual(a["parts"], b["parts"])
        for module in (fixed, generate):
            self.assertEqual(module.plan(prompt), module.plan(prompt, lessons=False))
            with self.assertRaises(ValueError):
                module.plan("bridge", lessons=False)

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            outfile = Path(tmp) / "models.zip"
            pack(outfile)
            with ZipFile(outfile) as arc:
                self.assertIsNone(arc.testzip())
                self.assertFalse(
                    any(
                        p.endswith(
                            (
                                "proposals.npz",
                                "evaluation.json",
                                "challenge.json",
                                "matches.json",
                                ".png",
                                ".jpg",
                                ".zip",
                            )
                        )
                        for p in arc.namelist()
                    )
                )
