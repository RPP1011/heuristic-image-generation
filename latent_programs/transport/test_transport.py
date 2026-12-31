"""Exercise released fits, anonymous fields and saved outcomes without source photos."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from affinity.fit import material
from affinity.generate import translate
from discovery.geometry import decode
from discovery.review import tasks
from recurrence.data import ROOT as PRIOR
from recurrence.render import summarize
from seams.test_seams import manual

from . import generate
from .bindings import study
from .bundle import pack
from .data import ALIGNED, ROOT
from .detail import report
from .detail import study as detail
from .fit import snapshot
from .flow import HIDDEN, predict, summary
from .match import encode, vote
from .motion import split
from .register import match, mix
from .render import LABELS
from .score import predictions, result
from .solve import fit
from .studio import geometry, programs


def read(p):
    return json.loads(p.read_bytes())


class TestTransport(unittest.TestCase):
    def test_solver(self):
        m = read(ROOT / "moments.json")
        p = read(ROOT / "weights.json")
        self.assertEqual(fit(m), p)
        counts = read(ROOT / "counts.json")
        self.assertEqual(len(counts), 32)
        self.assertEqual(sum(counts.values()), 58444)
        self.assertFalse(set(counts).intersection(split()))
        self.assertEqual(len(p["weights"]), len(m["columns"]))

    def test_translation(self):
        rng = np.random.default_rng(25049)
        img = rng.integers(0, 256, (128, 128, 3), dtype="uint8")
        out = vote(encode(img) @ encode(np.roll(img, 8, axis=1)).T)
        np.testing.assert_allclose(
            np.median(out[2:-2, 2:-2], axis=(0, 1)), [8, 0], atol=0.6
        )

    def test_signed_bands(self):
        # Dark alternating cells should retain their mean after subtraction.
        a = np.indices((192, 192)).sum(0) % 2
        im = np.stack([a * 80 + 10] * 3, 2).astype("uint8")
        view = SimpleNamespace(rgb=im, context=im, sdf=np.full(im.shape[:2], 9, "f"))
        (x, s, _), _, c = match([(view, False)] * 3)
        self.assertEqual(x.dtype, np.float32)
        ids = np.ones((48, 48), int)
        for out in [material(x, s, ids)[0], mix(x, s, ids, c)[0]]:
            self.assertAlmostEqual(float(out.mean()), 50, places=2)

    def test_landmarks(self):
        self.assertEqual(sum(1 for _ in predictions()), 12234)
        with np.load(ROOT / "distances.npz") as f:
            r = result(f["names"], f["counts"], f["distance"])
            self.assertEqual(r, read(ROOT / "landmarks.json"))
            self.assertEqual(len(r["categories"]), 18)
            self.assertEqual(r["landmarks"], 88328)
            self.assertTrue(r["transfer"] and r["learned_weights"])
            self.assertFalse(r["consensus"])

    def test_flow(self):
        with np.load(ROOT / "regions.npz") as a, np.load(ROOT / "flow.npz") as b:
            self.assertEqual(a["regions"].shape, (96, 5, 48, 48))
            self.assertEqual(set(a["clip"]), set(split()))
            self.assertTrue(HIDDEN[b["sites"]].all())
            pred = predict(
                np.flatnonzero(HIDDEN)[:5],
                np.flatnonzero(~HIDDEN),
                np.full(((~HIDDEN).sum(), 2), 3, "f"),
                a["regions"][0],
            )
            np.testing.assert_allclose(pred, 3, atol=0.00001)
            for k, v in summary(b["clip"], b["truth"], b["pred"]).items():
                self.assertEqual(v, read(ROOT / "flow.json")[k])

    def test_fits(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        self.assertEqual(read(ROOT / "bindings.json"), study())
        for name, n in [("base", 379), ("lessons", 96)]:
            with (
                np.load(ROOT / (name + ".npz")) as a,
                np.load(ALIGNED / (name + ".npz")) as b,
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
            for root in [ROOT, ALIGNED]:
                new = read(root / f)
                self.assertEqual(new.keys(), previous.keys())
                for word in new:
                    for a, b in zip(new[word], previous[word], strict=True):
                        self.assertEqual(a["sources"], b["sources"])
                        self.assertEqual(len(set(a["sources"])), 3)
                        self.assertEqual(a["mirror"], b["mirror"])
                        self.assertGreater(a["min_weight"], 0)

    def test_signal(self):
        image = np.random.default_rng(17821).integers(
            0, 256, (48, 48, 3), dtype="uint8"
        )
        ones = np.ones((48, 48), bool)
        r = detail([image] * 3, ones, [image])
        np.testing.assert_allclose(r, np.ones((3, 3)), atol=1e-6)
        values = read(ROOT / "detail.json")
        rows = values.pop("rows")
        self.assertEqual(report(rows), values)
        self.assertEqual(values["missing"], 0)
        self.assertEqual(values["poses"], 475)
        self.assertEqual(values["words"], 80)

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
        for folder in (ALIGNED, ROOT):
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
                                "regions.npz",
                                "flow.npz",
                                "distances.npz",
                            )
                        )
                        for k in f.namelist()
                    )
                )
