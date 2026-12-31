"""Check inference, the source audit and the complete outcome record offline."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from contrastive import test_contrastive as primary
from discovery.geometry import decode
from discovery.review import SET, tasks
from distinctive.data import ROOT as PRIOR
from distinctive.data import SPLITS
from elastic.mesh import DRAWS, lattice
from elastic.predict import inspect

from . import (
    candidates,
    evaluate_focus,
    focus,
    interpolate,
    paint,
    score,
    shape,
    sites,
    video,
)
from .bundle import pack
from .data import FIXED, METHODS, MODELS, PANELS, ROOT
from .fit import snapshot
from .fusion import Q, fuse, triangles


def read(path):
    return json.loads(path.read_bytes())


class TestConsensus(unittest.TestCase):
    def test_fusion(self):
        rng = np.random.default_rng(72)
        x = rng.uniform(0, 255, (3, 48, 48, 3)).astype("f")
        y, q = fuse(x)
        self.assertTrue(np.all(q.sum(1) == Q))
        self.assertTrue(q.min() > 0 and q.max() <= 0.65 * Q)
        self.assertTrue(np.all(q[0] == q[0, :, :1, :1]))
        np.testing.assert_array_equal(fuse(x)[0], y)
        np.testing.assert_allclose(
            fuse(np.repeat(x[:1], 3, axis=0))[0], x[0], atol=1e-4
        )
        for i in range(3):
            other = x.copy()
            other[i] *= 0.5
            self.assertGreater(abs(fuse(other)[0] - y).mean(), 1.0)

    def test_grid(self):
        a = np.stack(np.indices((9, 9))[::-1], axis=-1)[None].astype(float)
        self.assertTrue((triangles(a + [3, -5]) == 1).all())
        self.assertTrue((triangles(a[:, :, ::-1]) == -1).all())
        a[0, 2, 2] = [0, 0]
        self.assertLess(triangles(a).min(), 0)

    def test_sources(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        for name, n in [("base", 379), ("lessons", 96)]:
            path = name + "-sources.json"
            old = read(PRIOR / path)
            for folder in (FIXED, ROOT):
                data = read(folder / path)
                self.assertEqual(old.keys(), data.keys())
                with np.load(folder / (name + ".npz")) as f:
                    words = f["words"]
                    self.assertEqual(len(words), n)
                    np.testing.assert_array_equal(
                        f["params"][..., 7] > 0, f["bindings"] > 0
                    )
                with np.load(folder / (name + "-mesh.npz")) as f:
                    np.testing.assert_array_equal(words, f["words"])
                    for nodes in f["nodes"]:
                        for mix in DRAWS:
                            self.assertGreater(inspect(lattice(nodes, mix))[1], 0)
                for w, rows in data.items():
                    for row, previous in zip(rows, old[w], strict=True):
                        if folder == FIXED:
                            for k in ["sources", "mirror"]:
                                self.assertEqual(row[k], previous[k])
                        self.assertEqual(len(set(row["sources"])), 3)
                        self.assertGreater(row["min_weight"], 0)
                        self.assertLessEqual(row["max_weight"], 0.65)
                        self.assertGreater(row["quality"][1][1], 0)
                        if name == "lessons":
                            self.assertTrue(
                                set(row["sources"]) <= set(SET["lessons"][w])
                            )
        self.assertEqual(score.deformation(), read(ROOT / "deformation.json"))

    def test_screening(self):
        seen = set(SET["train"]) | {
            uid for ids in SET["lessons"].values() for uid in ids
        }
        for name in PANELS:
            with np.load(ROOT / (name + ".npz")) as f:
                self.assertEqual(f["methods"].tolist(), METHODS)
                self.assertFalse(seen.intersection(f["ids"]))
                seen.update(f["ids"])
                c = f["cues"].T
                base = f["scores"][:, 0]
                own = base + 1.65 * c[0] + 1.10 * c[1] + 1.18 * c[3] + 1.12 * c[4]
                np.testing.assert_allclose(
                    f["scores"],
                    np.stack([base, own, own - 2.25 * c[6], own - 2.25 * c[7]], 1),
                )
            rows = read(ROOT / (name + "-matches.json"))
            actual = score.summarize(rows)
            self.assertEqual(actual, read(ROOT / (name + "-scores.json")))
            if name in SPLITS:
                earlier = read(PRIOR / (name + "-scores.json"))
                np.testing.assert_allclose(
                    np.array(actual["all"]["means"])[:2, :, 0],
                    np.array(earlier["mean"])[:2, :, 0],
                )

    def test_candidates(self):
        rows = read(ROOT / "candidate-rows.json")
        self.assertEqual(set(rows), set(SET["words"]))
        self.assertEqual(candidates.summarize(rows), read(ROOT / "candidates.json"))
        self.assertTrue(candidates.qualifies([True, True, 20, 20, 15, 2], True))
        for d in [
            [True, True, 20, 21, 15, 2],
            [True, True, 20, 20, 15, 3],
            [True, False, 20, 20, 15, 0],
        ]:
            self.assertFalse(candidates.qualifies(d, True))

    def test_attribution(self):
        rows = read(ROOT / "evaluation.json")
        old = read(PRIOR / "evaluation.json")
        traces = read(ROOT / "maps.json")
        self.assertEqual(score.diagnosis(rows, traces), read(ROOT / "attribution.json"))
        with np.load(ROOT / "sites.npz") as data:
            self.assertEqual(len(data.files), 3 * 379)
            for m, name in zip(shape.MODELS, MODELS, strict=True):
                bank = m.vocabulary()
                for w, fields in rows.items():
                    self.assertEqual(fields["previous"], old[w]["distinctive"])
                    for k, row in enumerate(fields[name]):
                        inside = sites.surface(bank, w, k)
                        hits, known = sites.unpack(data, name, w, k, inside)
                        sites.check(hits, known, inside, row["values"])

    def test_video(self):
        jobs = read(ROOT / "video-inputs.json")
        self.assertEqual(jobs, [list(x) for x in video.trials()])
        hidden = {t for _, _, t in jobs}
        self.assertEqual(len(hidden), 64)
        self.assertFalse(hidden.intersection(p for _, paths, _ in jobs for p in paths))
        with ZipFile(ROOT / "video.zip") as f:
            self.assertEqual(
                set(f.namelist()),
                {f"{key}-{v}.png" for key, _, _ in jobs for v in video.NAMES},
            )
            self.assertIsNone(f.testzip())
        self.assertEqual(
            interpolate.report(read(ROOT / "video-rows.json")),
            read(ROOT / "video-results.json"),
        )

    def test_manual(self):
        prompt = "a red boat left of a blue cat"
        for i in range(3):
            z = paint.plan(prompt, fit=i)
            bare = shape.MODELS[i].plan("boat left of cat", 23)
            self.assertFalse(np.array_equal(decode(z), decode(bare)))
            for j in (1, 2):
                bent = paint.plan(prompt, fit=i, subject=j, mix=[0.2, 0.65, 0.15])
                self.assertFalse(np.array_equal(decode(z), decode(bent)))
                for a, b in zip(
                    bent["groups"][j]["parts"], z["groups"][j]["parts"], strict=True
                ):
                    a.pop("warp")
                    a.update(x=b["x"], y=b["y"])
                self.assertEqual(z, bent)

    def test_images_and_edits(self):
        suite = set(tasks())
        for root in (FIXED, ROOT):
            entries = read(root / "manifest.json")
            self.assertEqual(set(entries), suite)
            with ZipFile(root / "images.zip") as f:
                self.assertEqual(len(f.namelist()), 520)
                for k, row in entries.items():
                    self.assertEqual(
                        hashlib.sha256(f.read(k + ".png")).hexdigest(), row["sha256"]
                    )
            reference = read(root / "reference-results.json")
            self.assertEqual(len(reference), 32)
            self.assertTrue(all("unsupported" in r for r in reference))
            self.assertEqual(len(read(root / "resemblance.json")["subjects"]), 720)
        primary.TestContrastive.check_edits(self, suite, ROOT, MODELS)
        self.assertEqual(read(ROOT / "geometry.json")["preserved_reversals"], 100)

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.zip"
            pack(path)
            with ZipFile(path) as f:
                self.assertIsNone(f.testzip())
                self.assertIn("run/distinctive/base-sources.json", f.namelist())
                self.assertFalse(
                    any(
                        k.endswith(
                            (
                                ".png",
                                ".jpg",
                                ".zip",
                                "sites.npz",
                                "-focus.npz",
                                "evaluation.json",
                                "-matches.json",
                                "candidates.json",
                            )
                        )
                        for k in f.namelist()
                    )
                )

    def test_focus(self):
        mask = np.zeros((32, 32), bool)
        mask[:16, :16] = True
        c = focus.evidence(mask, (np.array([[0, 0.25, 0.25, 0]]),), 1)
        np.testing.assert_array_equal(c, [0.25, 1, -0.25, 0.75])
        for p in PANELS:
            with np.load(ROOT / (p + "-focus.npz")) as f:
                prior = read(ROOT / (p + "-matches.json"))
                np.testing.assert_allclose(
                    f["ranks"],
                    [
                        focus.scores(r[3], c)
                        for r, c in zip(prior, f["cues"], strict=True)
                    ],
                )
            self.assertEqual(evaluate_focus.test(p), read(ROOT / (p + "-focus.json")))
