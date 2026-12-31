"""Regression and audit checks for signed spatial evidence in one scene grid."""

import hashlib
import json
import unittest
from copy import deepcopy
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from backdrops.haar import split
from codec import encode, render
from confluence.code import book, decode
from confluence.data import ROOT as OLD
from confluence.manual import hand_code, written
from confluence.studio import EXAMPLES
from confluence.trials import pack
from discovery.review import tasks

from .assess import report
from .choice import HAAR, dictionary, projection, quantize
from .data import OPTIONS, ROOT
from .field import contrasts, offsets, solve
from .generate import constraints, plan, solve_program
from .measure import hashes
from .trials import FOLDERS, edit, sha


class TestHarmonics(unittest.TestCase):
    def test_basis(self):
        np.testing.assert_array_equal(HAAR.T @ HAAR, np.eye(4) * 4)
        a, _ = dictionary()
        np.testing.assert_allclose(
            np.square(a).mean(1).sum(1), (book().astype(float) ** 2).mean(1), atol=1e-12
        )

    def test_scores(self):
        # Coefficient projection must be equivalent to the inner product
        # in the original cell before quantizing the local gain.
        rng = np.random.default_rng(8642)
        a = rng.normal(127, 37, (256, 256, 3))
        x = split(a)[0] * 31 / 255
        f = split(a.mean(2))[1]
        _, _, scores = projection(x, f)
        u = a.mean(2).reshape(64, 4, 64, 4).transpose(0, 2, 1, 3).reshape(4096, 16)
        np.testing.assert_allclose(
            scores, (u - u.mean(1, keepdims=True)) @ book().T / 16, atol=1e-10
        )
        self.assertLess((quantize(x, f) != encode(a[None], book())[0]).sum(), 8)

    def test_cost_and_dc(self):
        rng = np.random.default_rng(889)
        x = rng.uniform(0, 31, (128, 128, 3))
        d = rng.normal(0, 4, (128, 128, 3))
        values = []
        z = quantize(x, d, linked=True, trace=values)
        self.assertEqual(len(values), 5)
        self.assertTrue(np.all(np.diff(values) <= 1.0e-7))
        np.testing.assert_array_equal(z[..., :3], quantize(x, d)[..., :3])

    def test_preserved_means(self):
        a = np.random.default_rng(67).uniform(0, 31, (32, 32, 3))
        delta = offsets(a)
        np.testing.assert_allclose(
            delta.reshape(32, 4, 32, 4, 3).mean((1, 3)), 0, atol=1e-12
        )
        for name in ("base", "lessons"):
            with (
                np.load(ROOT / (name + ".npz")) as current,
                np.load(OLD / (name + ".npz")) as old,
            ):
                np.testing.assert_array_equal(current["words"], old["words"])
                import cv2

                np.testing.assert_array_equal(
                    [
                        cv2.resize(v, (16, 16), interpolation=cv2.INTER_AREA)
                        for v in current["statistics"]
                    ],
                    old["statistics"],
                )
        before = json.loads((ROOT / "retention.json").read_text())
        self.assertEqual(before["before"], before["after"])
        self.assertEqual(before["after"], hashes())

    def test_interventions(self):
        p = [constraints(EXAMPLES[2], 1049, mode=m)[0] for m in OPTIONS]
        for q in p[1:]:
            self.assertEqual(q["nodes"], p[0]["nodes"])
        a, b, c, d = [np.array(solve_program(q)["tokens"]) for q in p]
        np.testing.assert_array_equal(a[..., :3], b[..., :3])
        np.testing.assert_array_equal(c[..., :3], d[..., :3])
        self.assertFalse(np.array_equal(b, c))

    def test_unchanged_evidence(self):
        p = written("bear")
        p["nodes"][0]["y"] = p["nodes"][1]["y"]
        b = deepcopy(p)
        b["nodes"].reverse()
        for node in b["nodes"]:
            node["points"].reverse()
        for a, v in zip(contrasts(p["nodes"]), contrasts(b["nodes"]), strict=True):
            np.testing.assert_array_equal(a, v)
        self.assertEqual(solve_program(p), solve_program(b))

    def test_no_layer(self):
        with (
            patch(
                "discovery.geometry.raster",
                side_effect=AssertionError("layered rendering"),
            ),
            patch("confluence.code.render", wraps=render) as emit,
        ):
            z = plan(EXAMPLES[0], 1049)
            self.assertEqual(list(z), ["tokens"])
            emit.assert_not_called()
            decode(z)
            emit.assert_called_once()
        code = hand_code()
        a = decode(code)
        code["tokens"][27][30] = [1, 2, 3, 4, 0]
        y, x = np.where((a != decode(code)).any(2))
        self.assertEqual(len(y), 16)
        self.assertTrue(np.all(x // 4 == 30) and np.all(y // 4 == 27))

    def test_both_directions(self):
        p, _ = constraints(EXAMPLES[0], 1049)
        x, h = solve(p)
        new, rid, n = edit(p)
        self.assertGreater(n, 0)
        self.assertGreater(rid, 0)
        self.assertEqual(new["nodes"][:-1], p["nodes"][:-1])
        self.assertFalse(np.array_equal(h, solve(new)[1]))
        new = deepcopy(p)
        new["ambient"] = (np.array(p["ambient"]) // 2).tolist()
        self.assertFalse(np.array_equal(x, solve(new)[0]))

    def test_hidden(self):
        with np.load(ROOT / "hidden.npz") as f:
            self.assertEqual(len(set(f["ids"])), 400)
            for other in ["validation", "ceiling"]:
                with np.load(OLD.parent / "quality" / (other + ".npz")) as q:
                    self.assertFalse(set(q["ids"]) & set(f["ids"]))
            self.assertEqual(
                report(f["values"], f["differences"]),
                json.loads((ROOT / "hidden.json").read_text()),
            )

    def test_archive(self):
        old = json.loads((OLD / "manifest.json").read_text())
        for mode, path in zip(OPTIONS[1:], FOLDERS, strict=True):
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertEqual(set(manifest), set(tasks()))
            with ZipFile(path / "images.zip") as z:
                self.assertEqual(len(z.namelist()), 520)
                for k, row in manifest.items():
                    self.assertEqual(sha(z.read(k + ".png")), row["sha256"])
                    for key in (
                        "subjects",
                        "terms",
                        "seed",
                        "setting",
                        "shape",
                        "kind",
                    ):
                        self.assertEqual(row[key], old[k][key])
            for k in ["p000", "p004"]:
                row = manifest[k]
                p, _ = constraints(" ".join(row["terms"]), row["seed"], mode=mode)
                self.assertEqual(pack(p), row["observations"])
                self.assertEqual(pack(solve_program(p)), row["code"])
        edits = json.loads((ROOT / "edits.json").read_text())
        self.assertEqual(set(edits), set(old))
        with ZipFile(ROOT / "edits.zip") as z:
            for k, row in edits.items():
                self.assertEqual(
                    hashlib.sha256(z.read(k + ".png")).hexdigest(), row["sha256"]
                )
                self.assertGreater(row["pixels"], 0)
                self.assertTrue(np.all(np.diff(row["objective"]) <= 1e-7))
        refs = json.loads((ROOT / "references.json").read_text())
        self.assertEqual(len(refs), 32)
        self.assertTrue(all("unsupported" in row for row in refs))
