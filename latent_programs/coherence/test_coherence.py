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
from recurrence.data import ROOT as PRIOR
from recurrence.render import summarize as geometry_report
from seams.test_seams import manual

from . import generate
from .attribution import report as source_report
from .attribution import trace_ids
from .bundle import pack
from .data import FIXED, ROOT
from .fit import METHODS, snapshot
from .groups import choices, triangles
from .render import LABELS
from .score import report
from .solve import solve
from .studio import programs
from .support import METHODS as LOCATIONS


def read(p):
    return json.loads(p.read_bytes())


class TestCoherence(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(
            solve(read(ROOT / "moments.json")), read(ROOT / "weights.json")
        )
        counts = read(ROOT / "training.json")
        self.assertEqual((len(counts), sum(counts.values())), (141, 1545))
        r = read(ROOT / "ranking.json")
        self.assertFalse(set(counts) & set(r["counts"]))
        self.assertEqual(len(r["rows"]), 87)
        x = np.stack(
            [np.mean([row[2] for row in rows], 0) for rows in r["rows"].values()]
        )
        self.assertEqual(interval(x), r["mean"])
        self.assertEqual(interval(x[:, [-1]] - x), r["difference"])

    def test_triangle(self):
        d = np.zeros((2, 3, 3))
        d[0, 0, 1] = d[0, 1, 0] = 5
        d[0, 1, 2] = d[0, 2, 1] = 3
        d[1, 0, 2] = d[1, 2, 0] = 1
        idx, flips, cost = triangles(d)
        np.testing.assert_array_equal(idx, [[0, 1, 2]])
        np.testing.assert_array_equal(flips, [[0, 1, 0]])
        self.assertEqual(cost[0], 0)
        # All three edges now prefer reflection. One must take a penalty.
        d[1, 0, 2] = d[1, 2, 0] = 0
        d[0, 0, 2] = d[0, 2, 0] = 1
        _, flips, cost = triangles(d)
        np.testing.assert_array_equal(flips, [[0, 1, 0]])
        self.assertAlmostEqual(cost[0], 0.54)
        selected = list(choices(d, np.array([0.0, 1.0, 2.0]), 3))
        self.assertEqual({order[0][0] for order, _ in selected}, {0, 1, 2})
        for order, _ in selected:
            self.assertFalse(order[0][1])
            self.assertEqual(len({k for k, _ in order}), 3)

    def test_split(self):
        ids = set(read(ROOT / "split.json")["test_ids"])
        self.assertEqual(len(ids), 2932)
        self.assertFalse(ids & set(read(ROOT / "training.json")))
        self.assertTrue(set(read(ROOT / "ranking.json")["counts"]) <= ids)
        with np.load(ROOT / "predictions.npz") as f:
            self.assertEqual(f["methods"].tolist(), LOCATIONS)
            self.assertEqual(f["fields"].shape, (3601, 4, 32, 4))
            self.assertTrue(set(f["ids"]) <= ids)
            keys = {
                (int(uid), str(w)) for uid, w in zip(f["ids"], f["names"], strict=True)
            }
            self.assertEqual(len(keys), 3601)
        rows = read(ROOT / "matches.json")
        self.assertTrue({(i, w) for i, w, _, _ in rows} <= keys)
        stored = read(ROOT / "results.json")
        self.assertEqual(stored["missing"], len(keys) - len(rows))
        for k, v in report(rows).items():
            self.assertEqual(stored[k], v)

    def test_sources(self):
        maps = read(ROOT / "maps.json")
        records = read(ROOT / "evaluation.json")
        self.assertEqual(set(records), set(SET["words"]))
        self.assertEqual(set(maps) - set(records), set(SET["lessons"]))
        self.assertFalse(
            trace_ids(maps) & set(map(int, read(ROOT / "split.json")["test_ids"]))
        )
        summary = source_report(records, maps)
        self.assertEqual(summary, read(ROOT / "attribution.json"))
        for method in METHODS:
            for key, n in [("poses", 379), ("singles", 256), ("pairs", 400)]:
                d = summary[key][method]
                self.assertEqual(d["appearances"], n)
                self.assertAlmostEqual(sum(x[0] for x in d["means"][8:12]), 1, places=5)
            self.assertEqual(summary["detail"][method]["poses"], 475)

    def test_fits(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        for name, phase, n in [("base", "fit", 379), ("lessons", "lessons", 96)]:
            with np.load(PRIOR / (name + ".npz")) as f:
                words = f["words"]
            self.assertEqual(len(words), n)
            candidates = read(PRIOR / (phase + "-scores.json"))
            previous = read(PRIOR / (name + "-sources.json"))
            for folder in (FIXED, ROOT):
                with np.load(folder / (name + ".npz")) as f:
                    np.testing.assert_array_equal(f["words"], words)
                    np.testing.assert_array_equal(
                        f["params"][..., 7] > 0, f["bindings"] > 0
                    )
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
                        if folder == FIXED:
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
