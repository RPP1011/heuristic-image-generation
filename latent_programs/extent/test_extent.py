"""Tests on the published study files. No training photos or test polygons needed."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from affinity.generate import translate
from discovery.geometry import decode
from discovery.review import SET, tasks
from recurrence.data import EARLIER
from recurrence.data import ROOT as PRIOR
from recurrence.render import summarize
from seams.test_seams import manual

from . import generate
from .bundle import pack
from .data import ROOT, SHAPE
from .fit import invariant, snapshot
from .material import integrate, surface
from .propose import METHODS, adjust
from .recover import report as reconstruction
from .render import LABELS
from .score import report
from .solve import Q, fit
from .spread import teachers, typical
from .studio import geometry, programs


def read(p):
    return json.loads(p.read_bytes())


class TestExtent(unittest.TestCase):
    def test_split(self):
        ids = set(read(ROOT / "split.json")["test_ids"])
        self.assertEqual(len(ids), 2932)
        self.assertFalse(ids.intersection(SET["train"]))
        for k in (*EARLIER, "recurrence"):
            self.assertFalse(
                ids.intersection(read(Path("run", k, "split.json"))["test_ids"])
            )
        words = read(ROOT / "fit.json")
        self.assertEqual(set(words), set(SET["words"]))
        for d in words.values():
            self.assertTrue(d.keys() <= set(SET["train"]))
        lessons = read(ROOT / "lessons.json")
        self.assertEqual(set(lessons), set(SET["lessons"]))
        for w, v in lessons.items():
            self.assertEqual(len(v), 8)
            self.assertFalse(ids.intersection(v))
            self.assertEqual(set(v), set(SET["lessons"][w]))
        self.assertEqual(read(ROOT / "retention.json"), snapshot())

    def test_regression(self):
        m = read(ROOT / "moments.json")
        p = read(ROOT / "weights.json")
        self.assertEqual(fit(m), p)
        a = np.array(m["centered"])
        x = a[:-1, :-1]
        weights = np.linalg.solve(x + np.diag(0.25 * x.diagonal() + 1e-6), a[:-1, -1])
        np.testing.assert_array_equal(np.rint(weights * Q), p["weights"])
        np.testing.assert_allclose(teachers(np.array([[2], [7], [9]])), [8, 5.5, 4.5])
        self.assertEqual(typical({"a": {"x": 0, "y": Q}}, "a", "x"), 1)
        self.assertLess(adjust(-3, 0.25), 0)
        self.assertGreater(adjust(-1, 0.25), 0)

    def test_gradients(self):
        image = np.random.default_rng(723).uniform(0, 255, (96, 64, 3)).astype("f")
        grad = [np.diff(image, axis=k) for k in (0, 1)]
        np.testing.assert_allclose(integrate(image, grad), image, atol=0.001, rtol=0)
        x = np.full((3, 96, 64, 3), 135, "f")
        labels = np.ones((24, 16), int)
        labels[:, :7] = 2
        v, w = surface(x, np.full(x.shape[:3], 8, "f"), labels)
        np.testing.assert_allclose(v, 135, atol=0.001)
        np.testing.assert_allclose(w.sum(0), 1, atol=1e-6)
        self.assertTrue((w > 0).all())

    def test_identity(self):
        self.assertEqual(invariant("base"), 379)
        self.assertEqual(invariant("lessons"), 96)
        for name in ["base-sources.json", "lessons-sources.json"]:
            original = read(PRIOR / name)
            for root in (SHAPE, ROOT):
                fitted = read(root / name)
                self.assertEqual(fitted.keys(), original.keys())
                for w in fitted:
                    for a, b in zip(fitted[w], original[w], strict=True):
                        self.assertEqual(a["sources"], b["sources"])
                        self.assertEqual(a["mirror"], b["mirror"])
                        self.assertGreater(a["min_weight"], 0)

    def test_scores(self):
        d = read(ROOT / "results.json")
        for k, v in report(
            read(ROOT / "matches.json"), read(ROOT / "forecasts.json")
        ).items():
            self.assertEqual(d[k], v)
        with np.load(ROOT / "proposals.npz") as f:
            self.assertEqual(f["methods"].tolist(), METHODS)
            self.assertEqual(f["fields"].shape, (d["proposed"], 6, 32, 4))
            ids = set(f["ids"])
            self.assertEqual(len(ids), d["photos"])
            self.assertTrue(ids <= set(read(ROOT / "split.json")["test_ids"]))
            self.assertEqual(len(set(f["names"])), 80)
            self.assertTrue(np.isfinite(f["scales"]).all())
        rows = read(ROOT / "recovery-rows.json")
        self.assertEqual(ids, set(rows))
        self.assertEqual(reconstruction(rows), read(ROOT / "recovery.json"))

    def test_manual(self):
        z = manual()
        updated = translate(z, 1, 0, 8, -6)
        self.assertEqual(z["groups"][1]["parts"][1], updated["groups"][1]["parts"][1])
        diff = np.any(decode(z) != decode(updated), axis=-1)
        self.assertTrue(diff.any() and not diff[:, 65:].any())
        a, b, c = programs("book left of bowl", 786)
        self.assertEqual(geometry(b), geometry(c))
        self.assertEqual(a["groups"][0], c["groups"][0])
        self.assertNotEqual(b, c)
        self.assertEqual(c, generate.plan("book left of bowl", 786, lessons=False))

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
            summarize(read(ROOT / "geometry-rows.json"), LABELS),
            read(ROOT / "geometry.json"),
        )
        edits = read(ROOT / "edits.json")
        self.assertEqual(set(edits), suite)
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
                                "proposals.npz",
                                "matches.json",
                                "challenge.json",
                            )
                        )
                        for k in f.namelist()
                    )
                )
