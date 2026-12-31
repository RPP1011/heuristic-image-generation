"""Tests from committed evidence alone. No need to download RGB or annotations."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from affinity.edits import png
from affinity.generate import translate
from discovery.geometry import body, component, corners, decode, scene
from discovery.review import SET, tasks
from recurrence.data import ROOT as PRIOR
from recurrence.render import summarize as geometry_report
from seams.test_seams import manual

from . import contain, frame, generate
from .audit import positions
from .bundle import pack
from .data import FIXED, ROOT
from .fit import snapshot
from .frame import positions as project_pair
from .mesh import DRAWS, PITCH, RHO, VERTICES, Q, bend, bound, lattice, project
from .predict import inspect
from .render import LABELS
from .score import score, summarize
from .studio import programs


def read(p):
    return json.loads(p.read_bytes())


class Elastic(unittest.TestCase):
    def test_extreme_projection(self):
        x = np.random.default_rng(99).normal(size=(3, 17, 17, 2)) * 45
        nodes = project(x)
        self.assertLessEqual(bound(nodes / Q).max(), PITCH * RHO)
        for d in [*DRAWS, [0.17, 0.55, 0.28]]:
            inspect(lattice(nodes, d))
        for d in ([0, 0, 0], [-1, 1, 1], [1, 0], [1, np.nan, 0]):
            with self.assertRaises(ValueError):
                lattice(nodes, d)

    def test_hand_mesh(self):
        g = body(
            32, 32, [component(i, 4 * i, 0, 4, 4, 0, [3, 12, 17]) for i in range(2)]
        )
        z = scene([g], 64)
        before = decode(z)
        grid = np.zeros_like(VERTICES)
        grid[0, 1] = [0, -25]
        grid[1, 1] = [15, 8]
        sites = np.array([[0, 0], [0, 1]])
        bend(g, sites, grid)
        a, b = [corners(g, p, {}) for p in g["parts"]]
        np.testing.assert_allclose(a[[1, 2]], b[[0, 3]], atol=0.00001)
        self.assertFalse(np.array_equal(before, decode(z)))
        sample = positions(sites, grid) + 30
        xy = np.moveaxis(np.indices((4, 4))[::-1], 0, -1).astype("f") + 0.5
        for i, q in enumerate([a, b]):
            src = np.float32([[0, 0], [4, 0], [4, 4], [0, 4]])
            m = cv2.getPerspectiveTransform(src, q)
            actual = cv2.perspectiveTransform(xy, m).reshape(-1, 2)
            np.testing.assert_allclose(sample[i], actual, atol=0.00001)

    def test_controls(self):
        prompt = "cup above pizza"
        default = generate.plan(prompt, 319)
        manual = generate.plan(prompt, 319, mix=[0.2, 0.65, 0.15], subject=2)
        self.assertEqual(default["groups"][:2], manual["groups"][:2])
        x, y = default["groups"][2], manual["groups"][2]
        self.assertNotEqual(x, y)
        for a, b in zip(x["parts"], y["parts"], strict=True):
            for k in a.keys() - {"x", "y", "warp"}:
                self.assertEqual(a[k], b[k])
        self.assertEqual(x["regions"], y["regions"])
        self.assertEqual(default, generate.plan(prompt, 319))
        with self.assertRaises(ValueError):
            generate.plan(prompt, 319, subject=3)

    def test_fit(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        for phase, n in [("base", 379), ("lessons", 96)]:
            earlier = read(PRIOR / (phase + "-sources.json"))
            new = read(FIXED / (phase + "-sources.json"))
            with (
                np.load(FIXED / (phase + ".npz")) as f,
                np.load(ROOT / (phase + ".npz")) as h,
            ):
                np.testing.assert_array_equal(f["words"], h["words"])
                np.testing.assert_array_equal(
                    f["params"][..., 7] > 0, f["bindings"] > 0
                )
                self.assertEqual(h["nodes"].shape, (n, 3, 17, 17, 2))
                self.assertLessEqual(bound(h["nodes"] / Q).max(), RHO * PITCH)
            for word in earlier:
                for old, row in zip(earlier[word], new[word], strict=True):
                    self.assertEqual(row["sources"], old["sources"])
                    self.assertEqual(row["mirror"], old["mirror"])
                    self.assertGreater(row["min_weight"], 0)
                    self.assertEqual(row["after"], 0)
                    self.assertEqual(len(set(row["sources"])), 3)
                    if phase == "lessons":
                        self.assertEqual(len(SET["lessons"][word]), 8)
                        self.assertLessEqual(
                            set(row["sources"]), set(SET["lessons"][word])
                        )
        m = read(ROOT / "mesh.json")
        self.assertEqual(m["meshes"], 2850)
        self.assertLessEqual(m["largest_bound"], RHO + 0.02)
        self.assertGreater(m["minimum_corner_determinant"], 0)

    def test_energy(self):
        # Half empty and half full predicts an empty target with energy .25.
        x = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(
            score(x, np.array([0.5, 0.5]), np.zeros((1, 2))), [[0.25, 0.25]]
        )
        with np.load(ROOT / "predictions.npz") as f:
            words = list(dict.fromkeys(f["words"].tolist()))
            self.assertFalse(np.any(f["wrong"] == f["words"]))
            self.assertEqual(len(words), 80)
        for name, archive, n in [("coco", "outcomes", 18640), ("lvis", "lvis", 58067)]:
            with (
                np.load(ROOT / (name + ".npz")) as f,
                np.load("run/profiles/" + archive + ".npz") as g,
            ):
                self.assertEqual(len(f["keys"]), n)
                np.testing.assert_array_equal(f["keys"], g["keys"])
                d = summarize(words, f["keys"], f["values"])
                self.assertEqual(d["all"], read(ROOT / (name + ".json"))["all"])
                self.assertFalse(d["all"]["pass_energy"])

    def test_framing(self):
        for gap in (1, 6, 11):
            a, b, ok = project_pair((6, 0, 7), (2, 3, 10), gap)
            costs = [
                ((x - 6) ** 2 + (y - 2) ** 2, x, y)
                for x in range(8)
                for y in range(3, 11)
                if y - x >= gap
            ]
            self.assertEqual(ok, bool(costs))
            self.assertEqual((a, b), min(costs)[1:] if costs else (0, 10))
        pairs = {k: v for k, v in tasks().items() if v[0] == "pair"}
        for model, report, file in [
            (frame, "frame", "framed"),
            (contain, "contain", "contained"),
        ]:
            d = read(ROOT / (report + ".json"))
            self.assertEqual(d["preserved_reversals"], 100)
            self.assertEqual(d["clipped"][-1], 0)
            self.assertEqual(d["correct"][-1], 200)
            with ZipFile(ROOT / (file + ".zip")) as f:
                self.assertEqual(set(f.namelist()), {k + ".png" for k in pairs})
                self.assertIsNone(f.testzip())
                k = next(iter(pairs))
                _, terms, seed = pairs[k]
                self.assertEqual(
                    f.read(k + ".png"), png(decode(model.plan(" ".join(terms), seed)))
                )
        self.assertEqual(d["severe"][-1], 0)

    def test_manual(self):
        z = manual()
        updated = translate(z, 1, 0, 8, -6)
        self.assertEqual(z["groups"][1]["parts"][1], updated["groups"][1]["parts"][1])
        diff = np.any(decode(z) != decode(updated), axis=-1)
        self.assertTrue(diff.any() and not diff[:, 65:].any())
        a, b, c = programs("cup above pizza", 319)
        self.assertEqual(a["groups"][0], b["groups"][0])
        self.assertEqual(a["groups"][0], c["groups"][0])
        self.assertNotEqual(b, c)
        self.assertEqual(c, generate.plan("cup above pizza", 319, lessons=False))

    def test_outputs(self):
        suite = set(tasks())
        for folder in (FIXED, ROOT):
            records = read(folder / "manifest.json")
            self.assertEqual(set(records), suite)
            with ZipFile(folder / "images.zip") as f:
                self.assertEqual(len(f.namelist()), 520)
                for k, row in records.items():
                    self.assertEqual(
                        hashlib.sha256(f.read(k + ".png")).hexdigest(), row["sha256"]
                    )
            rows = read(folder / "reference-results.json")
            self.assertEqual(len(rows), 32)
            self.assertTrue(all("unsupported" in row for row in rows))
        self.assertEqual(
            geometry_report(read(ROOT / "geometry-rows.json"), LABELS),
            read(ROOT / "geometry.json"),
        )
        edits = read(ROOT / "edits.json")
        self.assertEqual(set(edits), suite)
        for row in edits.values():
            self.assertGreater(row["changed"], 0)
            self.assertEqual(row["outside"], 0)
        with ZipFile(ROOT / "edited.zip") as f:
            self.assertEqual(set(f.namelist()), {k + ".png" for k in suite})
            self.assertIsNone(f.testzip())

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "archive.zip"
            pack(p)
            with ZipFile(p) as f:
                self.assertIsNone(f.testzip())
                self.assertFalse(
                    any(
                        k.endswith(
                            (
                                ".jpg",
                                ".png",
                                ".zip",
                                "outcomes.npz",
                                "lvis.npz",
                                "predictions.npz",
                            )
                        )
                        for k in f.namelist()
                    )
                )
