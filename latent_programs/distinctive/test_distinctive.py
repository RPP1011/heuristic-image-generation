"""Tests from committed evidence alone. No need to download RGB or annotations."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from affinity.generate import translate
from discovery.geometry import decode
from discovery.hidden import interval
from discovery.review import SET, tasks
from elastic.mesh import DRAWS, lattice
from elastic.predict import inspect
from recurrence.data import ROOT as PRIOR
from recurrence.render import summarize as geometry_report
from seams.test_seams import manual

from . import generate, score
from .attribution import report as source_report
from .attribution import trace_ids
from .bundle import pack
from .data import FIXED, ROOT, SPLITS
from .evidence import Bank
from .features import appearance, describe
from .fit import METHODS, snapshot
from .render import LABELS
from .studio import programs
from .surface import data as surf
from .surface import shape
from .surface.fit import snapshot as surface_snapshot
from .surface.fit import weights
from .surface.render import LABELS as SURFACE_LABELS
from .surface.score import summary
from .surface.studio import programs as surface_programs


def read(p):
    return json.loads(p.read_bytes())


class TestDistinctive(unittest.TestCase):
    def test_features(self):
        rgb = np.random.default_rng(123).integers(256, size=(96, 96, 3), dtype="uint8")
        mask = np.zeros((96, 96), "uint8")
        self.assertIsNone(describe(rgb, mask))
        mask[:] = 1
        lab = rgb.astype("f")
        x, y = appearance(lab, mask.astype("f"), mask)
        a, b = appearance(lab, mask.astype("f"), mask, dense=True)
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b[4::9], y)
        self.assertEqual((len(y), len(b)), (16, 144))

    def test_leave_photo_out(self):
        bank = Bank.__new__(Bank)
        bank.ids = np.array(["3", "3", "4", "5"])
        bank.background = np.array([1, 3])
        bank.idx = {"word": np.array([0, 2])}
        bank.x = np.array([[1.0, 0], [1.0, 0], [0, 1], [0, 1]])
        bank.y = np.repeat(bank.x[:, None, :], 16, axis=1)
        x, y = bank.x[0].copy(), bank.y[0].copy()
        self.assertEqual(bank.votes("3", ["word"], x, y), [[0.0] * 3])
        bank.x[0] = bank.y[0] = [0, 1]
        self.assertEqual(bank.votes("3", ["word"], x, y), [[0.0] * 3])
        self.assertLess(bank.votes("9", ["word"], x, y)[0][-1], 0)

    def test_split(self):
        seen = set()
        for phase, n in [
            ("fit", 2924),
            ("lessons-evidence", 128),
            ("recurrence", 3432),
            ("coherence", 3601),
        ]:
            with np.load(ROOT / (phase + ".npz")) as f:
                ids = set(f["ids"])
                self.assertEqual(len(set(zip(f["ids"], f["words"], strict=True))), n)
                self.assertFalse(ids & seen)
                seen.update(ids)
                self.assertTrue(np.isfinite(f["rank"]).all())
                if phase not in SPLITS:
                    self.assertTrue(
                        set(f["words"])
                        == set(SET["words" if phase == "fit" else "lessons"])
                    )
        with np.load(ROOT / "fit.npz") as f:
            self.assertTrue(
                trace_ids(read(ROOT / "maps.json")) <= set(map(int, f["ids"]))
            )

    def test_forecasts(self):
        for split in SPLITS:
            records, _ = score.read(split)
            units = read(ROOT / (split + "-units.json"))
            report = read(ROOT / (split + "-scores.json"))
            self.assertEqual(score.matches(records), units["pairs"])
            self.assertEqual(score.assignments(units["pairs"]), report["assignment"])
            for k, v in score.rank(units["proposals"]).items():
                self.assertEqual(report[k], v)
            points = read(ROOT / (split + "-points.json"))
            trials = read(ROOT / (split + "-points-units.json"))
            self.assertEqual(set(trials["sources"]), set(units["pairs"]))
            self.assertEqual(
                set(trials["sources"]), {v[0] for v in trials["sources"].values()}
            )
            for name, table in zip(["real", "displaced"], trials["pairs"], strict=True):
                self.assertEqual(points[name], score.assignments(table))
                for uid, rows in table.items():
                    self.assertNotEqual(uid, trials["sources"][uid][0])
                    self.assertEqual(
                        [r[:2] for r in rows], [r[:2] for r in units["pairs"][uid]]
                    )
            gain = interval(
                np.array(
                    [
                        np.mean(
                            [
                                r[2][2] - s[2][2]
                                for r, s in zip(
                                    real, trials["pairs"][1][uid], strict=True
                                )
                            ]
                        )
                        for uid, real in trials["pairs"][0].items()
                    ]
                )
            )
            self.assertEqual(gain, points["panels"]["all"]["gain"])

    def test_attribution(self):
        maps = read(ROOT / "maps.json")
        records = read(ROOT / "evaluation.json")
        self.assertEqual(set(records), set(SET["words"]))
        self.assertEqual(set(maps) - set(records), set(SET["lessons"]))
        result = source_report(records, maps)
        self.assertEqual(result, read(ROOT / "attribution.json"))
        for method in METHODS:
            for key, n in [("poses", 379), ("singles", 256), ("pairs", 400)]:
                d = result[key][method]
                self.assertEqual(d["appearances"], n)
                self.assertAlmostEqual(sum(x[0] for x in d["means"][8:12]), 1, places=5)
            self.assertEqual(result["detail"][method]["poses"], 475)
        mixtures = read(surf.ROOT / "results.json")
        for k, v in summary(mixtures["records"]).items():
            self.assertEqual(mixtures[k], v)
        for w, rows in mixtures["records"].items():
            for a, b in zip(rows, records[w]["distinctive"], strict=True):
                np.testing.assert_allclose(a["mix"][0], b["values"][8:12])
                np.testing.assert_allclose(np.sum(a["mix"], 1), 1, atol=1e-6)

    def test_spatial_weights(self):
        rng = np.random.default_rng(723)
        x = rng.uniform(0.001, 1, (3, 28, 28))
        scores = rng.uniform(-2, 2, x.shape)
        q = weights(x, scores)
        self.assertTrue((q > 0).all())
        np.testing.assert_array_equal(q.sum(0), 65535)
        self.assertFalse(np.array_equal(q, weights(x, 0.0)))

    def test_fits(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        self.assertEqual(read(surf.ROOT / "retention.json"), surface_snapshot())
        for name, phase, n in [("base", "fit", 379), ("lessons", "lessons", 96)]:
            with np.load(PRIOR / (name + ".npz")) as f:
                words = f["words"]
            self.assertEqual(len(words), n)
            candidates = read(PRIOR / (phase + "-scores.json"))
            previous = read(ROOT / (name + "-sources.json"))
            with np.load(ROOT / (name + ".npz")) as f:
                geom, links = f["params"][..., 7:], f["bindings"]
            for folder in (FIXED, ROOT, surf.FIXED, surf.ROOT):
                with np.load(folder / (name + ".npz")) as f:
                    np.testing.assert_array_equal(f["words"], words)
                    np.testing.assert_array_equal(
                        f["params"][..., 7] > 0, f["bindings"] > 0
                    )
                    if folder in (surf.FIXED, surf.ROOT):
                        np.testing.assert_array_equal(f["params"][..., 7:], geom)
                        np.testing.assert_array_equal(f["bindings"], links)
                new = read(folder / (name + "-sources.json"))
                self.assertEqual(new.keys(), previous.keys())
                for word in new:
                    if name == "lessons":
                        self.assertEqual(len(candidates[word]), 8)
                        self.assertEqual(
                            set(candidates[word]), set(SET["lessons"][word])
                        )
                    for a, b in zip(new[word], previous[word], strict=True):
                        self.assertTrue(set(a["sources"]) <= set(candidates[word]))
                        if folder in (surf.FIXED, surf.ROOT):
                            self.assertEqual(a["sources"], b["sources"])
                            self.assertEqual(a["mirror"], b["mirror"])
                        self.assertEqual(len(set(a["sources"])), 3)
                        self.assertGreater(a["min_weight"], 0)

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

        region, foreground, local = surface_programs("cup above pizza", 319)
        self.assertEqual(region, c)
        self.assertNotEqual(foreground, local)
        self.assertFalse(np.array_equal(decode(foreground), decode(local)))

    def test_optional_bends(self):
        code = shape.fields()
        record = read(surf.ROOT / "mesh.json")
        self.assertEqual(set(code), set(SET["words"]) | set(SET["lessons"]))
        for w, items in code.items():
            expected = [
                inspect(lattice(nodes, mix)) for nodes in items for mix in DRAWS
            ]
            np.testing.assert_allclose(expected, record["by_word"][w])
        self.assertEqual(sum(len(items) for items in code.values()), 475)
        args = ("tree right of apple", 23)
        for material, z in enumerate(surface_programs(*args)):
            for i in (1, 2):
                new = shape.plan(
                    *args, material=material, subject=i, mix=[0.2, 0.65, 0.15]
                )
                self.assertFalse(np.array_equal(decode(z), decode(new)))
                for a, b in zip(
                    new["groups"][i]["parts"], z["groups"][i]["parts"], strict=True
                ):
                    a.pop("warp")
                    a.update(x=b["x"], y=b["y"])
                self.assertEqual(z, new)
        with self.assertRaises(ValueError):
            shape.plan("tree", 23, mix=[1.0, 0.0, 0.0], subject=2)

    def test_outputs(self):
        suite = set(tasks())
        for folder in (FIXED, ROOT, surf.FIXED, surf.ROOT):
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
        for root, labels in ((ROOT, LABELS), (surf.ROOT, SURFACE_LABELS)):
            self.check_edits(suite, root, labels)

    def check_edits(self, suite, root, labels):
        self.assertEqual(
            geometry_report(read(root / "geometry-rows.json"), labels),
            read(root / "geometry.json"),
        )
        edits = read(root / "edits.json")
        self.assertEqual(set(edits), suite)
        for row in edits.values():
            self.assertGreater(row["changed"], 0)
            self.assertEqual(row["outside"], 0)
        with ZipFile(root / "edited.zip") as f:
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
                                "lessons-evidence.npz",
                                "/fit.npz",
                                "proposals.npz",
                            )
                        )
                        for k in f.namelist()
                    )
                )
