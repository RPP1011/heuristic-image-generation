"""Replay the held-out results and geometry controls without source data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from backdrops import mean
from discovery.review import SET, tasks

from . import generate, opposite
from .bundle import pack
from .generate import ROOT
from .predict import quantized
from .scale import area
from .score import measure, score


def read(file):
    return json.loads(file.read_text())


class TestTransfer(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(quantized(), generate.radii())
        with np.load(ROOT / "predictions.npz") as arc:
            self.assertEqual(arc["areas"].shape, (2016, 4, 3, 2))
            self.assertEqual(arc["seeds"].tolist(), SET["seeds"])
            data = read(ROOT / "test.json")
            self.assertTrue(
                set(data["matched"])
                <= set(read(Path("run/backdrops/split.json"))["test_ids"])
            )
            self.assertEqual(score(data, arc), read(ROOT / "results.json"))
            a, b = arc["pairs"][998]
            s = int(arc["seeds"][1])
            areas = arc["areas"][998, 1]
            for module, expected in zip([mean, opposite, generate], areas, strict=True):
                z = module.plan(f"{a} right of {b}", s, lessons=False)
                self.assertEqual(z, module.plan(f"{a} right of {b}", s))
                np.testing.assert_allclose(list(map(area, z["groups"][1:])), expected)

    def test_scores(self):
        predicted = np.array([[[0.8, 0.2], [0.2, 0.8], [0.5, 0.5]]])
        actual, truth = measure(predicted, [0.8, 0.2])
        np.testing.assert_array_equal(actual[:, :2], [[1, 0], [0, 4], [0.5, 2]])
        self.assertEqual(truth, [0.2, 0.8, 2.0, 1])
        tied, _ = measure(predicted, [0.8, 0.8])
        self.assertEqual(tied[:, 0].tolist(), [0.5] * 3)

    def test_archives(self):
        previous = read(mean.ROOT / "manifest.json")
        checks = read(ROOT / "geometry-rows.json")
        suite = tasks()
        self.assertEqual(set(checks), {k for k, t in suite.items() if t[0] == "pair"})
        self.assertEqual(len(checks), 200)
        for root in [opposite.ROOT, ROOT]:
            manifest = read(root / "manifest.json")
            self.assertEqual(manifest.keys(), suite.keys())
            refs = read(root / "reference-results.json")
            self.assertEqual(len(refs), 32)
            self.assertTrue(all("unsupported" in x for x in refs))
            with ZipFile(root / "images.zip") as archive:
                self.assertEqual(len(archive.namelist()), 520)
                for key, (kind, _, _) in suite.items():
                    self.assertEqual(
                        hashlib.sha256(archive.read(key + ".png")).hexdigest(),
                        manifest[key]["sha256"],
                    )
                    if kind != "pair":
                        self.assertEqual(previous[key], manifest[key])
        for term in [SET["words"][0], next(iter(SET["lessons"]))]:
            self.assertEqual(generate.plan(term), mean.plan(term))

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.zip"
            pack(path)
            with ZipFile(path) as arc:
                self.assertIsNone(arc.testzip())
                self.assertEqual(
                    json.loads(arc.read("run/framing/radii.json")), generate.radii()
                )
                self.assertFalse(
                    any(
                        n.endswith(
                            ("test.json", "challenge.json", ".png", ".jpg", ".zip")
                        )
                        for n in arc.namelist()
                    )
                )
