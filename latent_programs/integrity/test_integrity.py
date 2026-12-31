"""Replay evidence from the contour intervention without a photo cache."""

import hashlib
import json
import unittest
from zipfile import ZipFile

import numpy as np

from affinity.generate import translate
from claims.data import PANELS
from contrastive import test_contrastive as primary
from discovery.geometry import decode
from discovery.review import SET, tasks
from distinctive.attribution import report
from paths import rivals
from seams.test_seams import manual

from . import contour, fit, paint, score, shape
from .data import ROOT, SHIFT
from .render import NAMES
from .score import read


class StudyChecks:
    def test_provenance(self):
        root = self.roots[0]
        self.assertEqual(read(root / "retention.json"), self.fit.snapshot())
        self.assertEqual(
            report(
                read(root / "evaluation.json"),
                read(root / "maps.json"),
                methods=self.labels,
            ),
            read(root / "audit.json"),
        )
        self.assertEqual(
            rivals.summary(read(root / "rival-rows.json")), read(root / "rivals.json")
        )
        for model in self.shape.MODELS:
            vocab = model.vocabulary()
            self.assertEqual(set(vocab), set(SET["words"]) | set(SET["lessons"]))
            self.assertEqual(sum(map(len, vocab.values())), 475)
            for poses in vocab.values():
                for state, _, ids in poses:
                    np.testing.assert_array_equal(state[..., 7] > 0, ids > 0)
        for path in self.roots:
            for phase, n in [("base", 379), ("lessons", 96)]:
                d = read(path / (phase + "-sources.json"))
                with (
                    np.load(path / (phase + ".npz")) as weights,
                    np.load(path / (phase + "-mesh.npz")) as mesh,
                ):
                    self.assertEqual(len(weights["words"]), n)
                    np.testing.assert_array_equal(mesh["words"], weights["words"])
                    self.assertEqual(len(mesh["nodes"]), n)
                    for w, poses in d.items():
                        self.assertEqual(
                            len(poses), np.count_nonzero(weights["words"] == w)
                        )
                        for p in poses:
                            self.assertEqual(len(set(p["sources"])), 3)
                            if phase == "lessons":
                                self.assertTrue(
                                    set(p["sources"]) <= set(SET["lessons"][w])
                                )

    def test_manual(self):
        z = manual()
        other = translate(z, 1, 0, 8, -6)
        self.assertEqual(z["groups"][1]["parts"][1], other["groups"][1]["parts"][1])
        self.assertFalse(np.array_equal(decode(z), decode(other)))
        prompt = "a red boat left of a blue cat"
        for i in range(3):
            original = self.paint.plan(prompt, fit=i)
            self.assertFalse(
                np.array_equal(
                    decode(original),
                    decode(self.shape.MODELS[i].plan("boat left of cat", 23)),
                )
            )
            for j in (1, 2):
                bent = self.paint.plan(prompt, fit=i, subject=j, mix=[0.2, 0.65, 0.15])
                image = decode(bent)
                self.assertFalse(np.array_equal(image, decode(original)))
                np.testing.assert_array_equal(
                    image, decode(json.loads(json.dumps(bent)))
                )
                for a, b in zip(
                    bent["groups"][j]["parts"],
                    original["groups"][j]["parts"],
                    strict=True,
                ):
                    a.pop("warp")
                    a.update(x=b["x"], y=b["y"])
                self.assertEqual(original, bent)

    def test_archives(self):
        suite = set(tasks())
        for root in self.roots:
            entries = read(root / "manifest.json")
            self.assertEqual(set(entries), suite)
            with ZipFile(root / "images.zip") as f:
                self.assertEqual(len(f.namelist()), 520)
                for key, row in entries.items():
                    self.assertEqual(
                        hashlib.sha256(f.read(key + ".png")).hexdigest(), row["sha256"]
                    )
            refs = read(root / "reference-results.json")
            self.assertEqual(len(refs), 32)
            self.assertTrue(all("unsupported" in r for r in refs))
            self.assertEqual(len(read(root / "resemblance.json")["subjects"]), 720)
        primary.TestContrastive.check_edits(self, suite, self.roots[0], self.labels)
        self.assertEqual(
            read(self.roots[0] / "geometry.json")["preserved_reversals"], 100
        )


class TestIntegrity(StudyChecks, unittest.TestCase):
    roots = (ROOT, SHIFT)
    fit, paint, shape, labels = fit, paint, shape, NAMES

    def test_contour(self):
        square = np.zeros((32, 32), bool)
        square[9:23, 9:23] = True
        im = (
            np.repeat(
                np.repeat(np.repeat(square[:, :, None], 3, 2), 3, 0), 3, 1
            ).astype("u1")
            * 255
        )
        step = contour.measure(im, square, 3)
        self.assertGreater(step[-1], step[-2] + 0.50)
        self.assertEqual(contour.measure(im * 0, square, 3)[-1], 0)
        for m in (np.ones_like(square), np.zeros_like(square), np.eye(32, dtype=bool)):
            self.assertTrue(
                np.isfinite(contour.increments(contour.measure(im, m, 3))).all()
            )

    def test_scores(self):
        for panel in ("sources", *PANELS):
            with np.load(ROOT / (panel + ".npz")) as f:
                self.assertEqual(f["fields"].tolist(), contour.FIELDS)
                np.testing.assert_allclose(
                    f["delta"], np.stack([contour.increments(v) for v in f["values"]])
                )
                np.testing.assert_allclose(
                    f["scores"], f["scores"][:, [0]] + f["delta"]
                )
        for panel in PANELS:
            raw = read(ROOT / (panel + "-rows.json"))
            stored = read(ROOT / (panel + "-scores.json"))
            for i, k in enumerate(("all", "known")):
                self.assertEqual(score.quarter(raw, i), stored[k])
        raw = read(ROOT / "source-rows.json")
        stored = read(ROOT / "leaders.json")
        choices = score.choose("base")
        self.assertEqual(stored["base"]["ids"], choices)
        for i, k in enumerate(("all", "common_known")):
            self.assertEqual(score.leaders(raw, choices, i), stored[k])
        for folder, j in [(ROOT, 3), (SHIFT, 2)]:
            for phase in ["base", "lessons"]:
                for poses in read(folder / (phase + "-sources.json")).values():
                    for p in poses:
                        for s, d in zip(p["scores"], p["evidence"], strict=True):
                            self.assertEqual(s, d["previous"] + d["increments"][j])
