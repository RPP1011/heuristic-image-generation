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
from discovery.review import tasks
from recurrence.data import ROOT as PRIOR
from recurrence.render import summarize as geometry_report
from seams.test_seams import manual

from . import generate
from .bundle import pack
from .data import ROOT, SHAPE
from .fit import boundary, snapshot
from .lvis import aliases, exclude
from .material import surface
from .model import forecast, normalize, reflect
from .predict import METHODS
from .render import LABELS
from .score import measure, polygon, summarize
from .solve import solve
from .spread import report as spread
from .studio import geometry, programs


def read(p):
    return json.loads(p.read_bytes())


class TestProfiles(unittest.TestCase):
    def test_weights(self):
        m = read(ROOT / "moments.json")
        fit = solve(m)
        self.assertEqual(fit, read(ROOT / "weights.json"))
        self.assertEqual(m["units"], 64)
        logs = read(ROOT / "training.json")
        self.assertEqual(len(logs), 64)
        self.assertTrue(
            all(v["other_per_pose"] == len(v["photos"]) - 3 > 0 for v in logs.values())
        )
        spec = read(ROOT.parent / "discovery/challenge.json")
        for w, rows in read(ROOT / "lessons-sources.json").items():
            self.assertEqual(len(spec["lessons"][w]), 8)
            self.assertTrue(
                all(set(r["sources"]) <= set(spec["lessons"][w]) for r in rows)
            )

    def test_normalize(self):
        a = np.zeros((48, 36), "f")
        a[5:25, 2:32] = 1
        a[5:9, 2:6] = 0
        b = np.zeros_like(a)
        b[9:29, 4:34] = a[5:25, 2:32]
        np.testing.assert_array_equal(normalize(a), normalize(b))
        self.assertRaises(ValueError, normalize, np.zeros_like(a))
        p = forecast(np.stack([reflect(normalize(a))] * 3))
        self.assertTrue(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1)
        np.testing.assert_allclose(p, p[:, ::-1], atol=1e-5)

    def test_surface(self):
        sample = (np.indices((192, 192)).sum(0) % 2 * 80 + 10).astype("f")
        rgb = np.repeat(sample[:, :, None], 3, axis=2)
        z = np.stack([rgb] * 3)
        s = np.full(z.shape[:-1], 9, "f")
        ids = np.ones((48, 48), int)
        self.assertTrue((boundary(s, np.zeros_like(ids, dtype="f")) == 1).all())
        out, shares = surface(z, s, ids)
        self.assertTrue(shares.min() > 0 and shares.max() < 1)
        self.assertAlmostEqual(float(out.mean()), 50, places=2)
        before, _ = surface(z, s, ids)
        for k in range(3):
            changed = z.copy()
            changed[k, :, :, 0] += 5
            new, _ = surface(changed, s, ids)
            self.assertGreater(float(abs(before - new).mean()), 0.02)

    def test_masks(self):
        t = polygon([[0, 0, 30, 0, 30, 40, 0, 40]])
        other = polygon([[1, 1, 61, 1, 61, 81, 1, 81]])
        np.testing.assert_array_equal(t, other)
        self.assertIsNone(polygon([]))
        self.assertEqual(measure(t[None], other)[0, 0], 0)
        self.assertEqual(measure(t[None], other)[0, 2], 1)
        a, b, c = aliases(
            [
                {"id": 9, "name": "ABC_X", "synonyms": ["w", "y"]},
                {"id": 10, "name": "other", "synonyms": ["W"]},
            ],
            ["w", "y"],
        )
        self.assertEqual((a, b, c), ({10: "w"}, {"other": "w"}, {"ABC_X": ["w", "y"]}))

    def test_outcomes(self):
        with np.load(ROOT / "predictions.npz") as f:
            self.assertEqual(f["methods"].tolist(), METHODS)
            words = f["words"].tolist()
            m = f["forecasts"]
            self.assertEqual(m.shape, (80, 6, 48, 48))
            for group in (m[:64], m[64:]):
                np.testing.assert_array_equal(
                    group[:, 1], np.roll(group[:, -1], -1, axis=0)
                )
        ids = set(map(int, read(ROOT / "split.json")["test_ids"]))
        self.assertEqual(len(ids), 2932)
        for name, path in [("scores", "outcomes"), ("lvis", "lvis")]:
            stored = read(ROOT / (name + ".json"))
            with np.load(ROOT / (path + ".npz")) as data:
                keys = data["keys"]
                self.assertEqual(len(keys), stored["instances"])
                self.assertEqual(len(set(keys[:, 1])), len(keys))
                self.assertTrue(np.isfinite(data["values"]).all())
                seen = set(keys[:, 0].astype(int))
                if name == "lvis":
                    self.assertFalse(seen & exclude())
                else:
                    self.assertTrue(seen <= ids)
                rows = [[*k, v] for k, v in zip(keys, data["values"], strict=True)]
                for k, v in summarize(rows, words).items():
                    self.assertEqual(stored[k], v)

    def test_fits(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        for name, n in [("base", 379), ("lessons", 96)]:
            with (
                np.load(ROOT / (name + ".npz")) as a,
                np.load(SHAPE / (name + ".npz")) as b,
            ):
                self.assertEqual(len(a["words"]), n)
                for key in ["words", "bindings", "contexts"]:
                    np.testing.assert_array_equal(a[key], b[key])
                np.testing.assert_array_equal(
                    a["params"][..., 7:], b["params"][..., 7:]
                )
                np.testing.assert_array_equal(
                    a["params"][..., 7] > 0, a["bindings"] > 0
                )
            f = name + "-sources.json"
            previous = read(PRIOR / f)
            for root in [ROOT, SHAPE]:
                new = read(root / f)
                self.assertEqual(new.keys(), previous.keys())
                for word in new:
                    for a, b in zip(new[word], previous[word], strict=True):
                        self.assertEqual(a["sources"], b["sources"])
                        self.assertEqual(len(set(a["sources"])), 3)
                        self.assertEqual(a["mirror"], b["mirror"])
                        self.assertGreater(a["min_weight"], 0)

    def test_spread(self):
        r = spread()
        self.assertEqual(read(ROOT / "spread.json"), r)
        for entry in r["decomposition"].values():
            for scores in entry["rows"].values():
                a, b, c = np.array(scores).T
                np.testing.assert_allclose(a - b, c, atol=1e-10)

    def test_manual(self):
        z = manual()
        updated = translate(z, 1, 0, 8, -6)
        self.assertEqual(z["groups"][1]["parts"][1], updated["groups"][1]["parts"][1])
        diff = np.any(decode(z) != decode(updated), axis=-1)
        self.assertTrue(diff.any() and not diff[:, 65:].any())
        a, b, c = programs("cup above pizza", 319)
        self.assertEqual(geometry(b), geometry(c))
        self.assertEqual(a["groups"][0], c["groups"][0])
        self.assertNotEqual(b, c)
        self.assertEqual(c, generate.plan("cup above pizza", 319, lessons=False))

    def test_outputs(self):
        suite = set(tasks())
        for folder in (SHAPE, ROOT):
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
