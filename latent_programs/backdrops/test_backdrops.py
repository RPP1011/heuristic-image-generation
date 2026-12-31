"""Offline replay, control and geometry checks using the released artifacts."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from discovery.geometry import decode, edit, raster
from discovery.review import SET, tasks
from referents import generate as earlier
from seams.test_seams import manual

from . import direct, generate, guided, mean, uniform
from .data import ROOT
from .haar import LEVELS, merge, orient, prediction, split
from .solve import model


def read(path):
    return json.loads(path.read_text())


class TestBackdrops(unittest.TestCase):
    def test_predictions(self):
        rng = np.random.default_rng(8701)
        for n in LEVELS:
            gray = rng.uniform(0, 255, (2 * n, 2 * n)).astype("f")
            rgb = np.repeat(gray[..., None], 3, axis=2)
            for image in (gray, rgb):
                coarse, detail = split(image)
                np.testing.assert_allclose(merge(coarse, detail), image, atol=6e-5)
                estimate, factor, v = prediction(coarse)
                self.assertTrue((factor.diagonal(axis1=2, axis2=3) > 0).all())
                np.testing.assert_array_equal(orient(orient(detail, v), v), detail)
                result = merge(coarse, orient(estimate, v))
                np.testing.assert_allclose(split(result)[0], coarse, atol=5e-5)
                if image.ndim == 2:
                    expected = result
                else:
                    np.testing.assert_allclose(
                        result, np.repeat(expected[..., None], 3, axis=2), atol=6e-5
                    )

    def test_replay(self):
        training = set(SET["train"])
        used = training | set().union(*SET["lessons"].values())
        for stage in [
            "contours",
            "affinity",
            "gestures",
            "seams",
            "referents",
            "backdrops",
        ]:
            ids = read(Path("run", stage, "split.json"))["test_ids"]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertFalse(used.intersection(ids))
            used.update(ids)
        self.assertEqual(len(ids), 2932)
        doc = read(ROOT / "moments.json")
        self.assertEqual(model(doc), read(ROOT / "weights.json"))
        for n in LEVELS:
            self.assertEqual(sum(doc[str(n)]["counts"]), 1024 * len(training))
        numbers = read(ROOT / "generalization.json")
        with np.load(ROOT / "errors.npz") as f:
            self.assertEqual(f["ids"].tolist(), ids)
            self.assertEqual(f["methods"].tolist(), numbers["methods"])
            for level, values in zip(
                f["levels"], f["values"].transpose(1, 0, 2, 3), strict=True
            ):
                case = numbers[str(level)]
                np.testing.assert_allclose(
                    values.mean(0), np.array(case["means"])[..., 0]
                )
                for i, j in [(2, 0), (3, 1)]:
                    self.assertGreater(case["savings"][i][j][1], 0)

    def test_modes(self):
        doc = read(ROOT / "retention.json")
        self.assertEqual(doc["before"], doc["after"])
        for name, digest in doc["before"].items():
            self.assertEqual(
                hashlib.sha256(Path(name).read_bytes()).hexdigest(), digest
            )
        for phase, count in [("base", 379), ("lessons", 96)]:
            modes = read(earlier.ROOT / (phase + "-sources.json"))
            with np.load(ROOT / (phase + ".npz")) as f:
                self.assertEqual(f["layout"].shape, (count, 32, 32, 3))
                self.assertEqual(f["energy"].shape, (count, 8, 8, 3))
                self.assertEqual(
                    f["words"].tolist(), [w for w in sorted(modes) for _ in modes[w]]
                )
            for word, rows in modes.items():
                valid = SET["train"] if phase == "base" else SET["lessons"][word]
                for row in rows:
                    self.assertEqual(len(set(row["sources"])), 3)
                    self.assertLessEqual(set(row["sources"]), set(valid))
        self.assertEqual(set(generate.vocabulary(False)), set(SET["words"]))
        self.assertEqual(len(generate.vocabulary()), 80)

    def test_conservation(self):
        rng = np.random.default_rng(31)
        x = rng.normal(123, 14, (64, 64, 3)).astype("f")
        delta = rng.normal(0, 10, x.shape).astype("f")
        for flag in [False, True]:
            smoothed = guided.diffuse(x, delta, flag)
            np.testing.assert_allclose(
                smoothed.sum((0, 1), dtype=float),
                delta.sum((0, 1), dtype=float),
                atol=0.001,
            )
            _, target, actual = guided.blend(x, x + delta, flag)
            self.assertAlmostEqual(actual, target, places=5)
            np.testing.assert_array_equal(guided.blend(x, x, flag)[0], x)
        rows = read(ROOT / "coherence-rows.json")
        self.assertEqual(rows.keys(), tasks().keys())
        for row in rows.values():
            self.assertTrue(row["same_subjects"])
            self.assertLess(np.ptp(row["rms"]), 1e-4)

    def test_geometry(self):
        z = manual()
        moved = edit(z, "one", 1, 0, x=-10, width=13, angle=15)
        a, b = decode(z), decode(moved)
        self.assertTrue((a != b).any())
        np.testing.assert_array_equal(a[:, 65:], b[:, 65:])
        z = guided.plan("boat above cat", 23)
        canvas = raster(z)
        with patch("discovery.geometry.tile_grid", return_value=False):
            np.testing.assert_array_equal(canvas, raster(z))
        change = edit(z, "one", 0, 0, x=0, angle=60)
        self.assertTrue((decode(change) != decode(z)).any())
        self.assertEqual(change["groups"][1:], z["groups"][1:])

    def test_archives(self):
        jobs = tasks()
        self.assertEqual(len(jobs), 520)
        for module in [mean, generate, uniform, guided]:
            root = module.ROOT
            manifest = read(root / "manifest.json")
            self.assertEqual(manifest.keys(), jobs.keys())
            attempts = read(root / "reference-results.json")
            self.assertEqual(len(attempts), 32)
            self.assertTrue(all("unsupported" in row for row in attempts))
            with ZipFile(root / "images.zip") as arc:
                self.assertEqual(len(arc.namelist()), 520)
                for key in jobs:
                    png = arc.read(key + ".png")
                    self.assertEqual(
                        hashlib.sha256(png).hexdigest(), manifest[key]["sha256"]
                    )
                for kind in ["base", "novel", "pair"]:
                    key = next(k for k, v in jobs.items() if v[0] == kind)
                    _, terms, seed = jobs[key]
                    args = (" ".join(terms), seed)
                    z = module.plan(*args)
                    self.assertEqual(z["groups"][1:], earlier.plan(*args)["groups"][1:])
                    if kind == "base":
                        self.assertEqual(z, module.plan(*args, lessons=False))
                    if module == guided:
                        self.assertEqual(direct.plan(*args), {**z, "readout": "rgb8"})
                    np.testing.assert_array_equal(
                        decode(z),
                        np.array(Image.open(io.BytesIO(arc.read(key + ".png")))),
                    )
