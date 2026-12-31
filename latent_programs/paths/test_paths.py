"""Offline checks of predictions, controlled weight changes, scoring and geometry."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from affinity.generate import translate
from consensus.data import ROOT as OLD
from consensus.sites import check, surface, unpack
from contrastive import test_contrastive as primary
from discovery.geometry import decode
from discovery.review import SET, tasks
from elastic.mesh import DRAWS, lattice
from elastic.predict import inspect
from seams.test_seams import manual
from transport.features import GRID

from . import (
    bands,
    bounds,
    bundle,
    gaps,
    matcher,
    ownership,
    paint,
    predict,
    rivals,
    score,
    shape,
)
from .data import LOCAL, ROOT
from .fit import snapshot
from .render import NAMES


def read(p):
    return json.loads(p.read_bytes())


class TestPaths(unittest.TestCase):
    def test_propagation(self):
        delta = np.array([2, -1])
        pick = (matcher.DELTAS == delta).all(1)
        costs = np.full((256, len(pick)), -50, "f")
        costs[:, pick] = 0
        incoming = matcher.step(costs.T[:, :16].copy())
        d = abs(matcher.DELTAS - delta).max(1)
        np.testing.assert_allclose(
            incoming[:, 0],
            np.select([d == 0, d == 1, d == 2], [0, -1.15, -2.10], -4.15),
        )
        shift = matcher.choose(costs + 0.6 * matcher.paths(costs), False)
        np.testing.assert_allclose(shift, np.broadcast_to(delta * 8, shift.shape))
        ground = GRID[:, None, :] + 8 * matcher.DELTAS
        np.testing.assert_array_equal(
            matcher.VALID, ((ground >= 0) & (ground < 128)).all(-1)
        )
        np.testing.assert_array_equal(
            GRID[matcher.TO[matcher.VALID]], ground[matcher.VALID]
        )

    def test_gaps(self):
        a = np.random.default_rng(721).integers(0, 256, (128, 128, 3), dtype="u1")
        for k in range(4):
            b = a.copy()
            b[k * 32 : k * 32 + 32] ^= 255
            np.testing.assert_array_equal(predict.masked(a, k), predict.masked(b, k))
            mask = gaps.low(predict.masked(a, k))
            self.assertEqual(mask.sum(), 64)
            for flip in [False, True]:
                target = np.full((16, 16, 2), 16, "f")
                if flip:
                    target[:, :, 0] = 127 - 2 * GRID[:, 0].reshape(16, 16) - 16
                base = target.copy()
                base[mask] = -66
                out = gaps.transfer(base, mask, flip)
                for x in out:
                    np.testing.assert_array_equal(x[~mask], base[~mask])
                np.testing.assert_allclose(out[-1], target, atol=1e-4)
                self.assertLess(out[-2, mask, 1].mean(), 16)

    def test_fields(self):
        for k, n, m in [("clips", 128, 10), ("spair", 2048, 3)]:
            with (
                np.load(ROOT / (k + ".npz")) as f,
                np.load(ROOT / (k + "-gaps.npz")) as g,
            ):
                self.assertEqual(f["delta"].shape, (n, m, 16, 16, 2))
                self.assertEqual(g["delta"].shape, (n, 4, 16, 16, 2))
                self.assertEqual(f["methods"].tolist(), predict.METHODS[-m:])
                self.assertEqual(g["methods"].tolist(), gaps.ALL[-4:])
                self.assertEqual(f["scale"], 64)
                self.assertEqual(g["scale"], 64)
                y = g["delta"]
                d = f["delta"][:, -1]
                blank = g["weak"]
                self.assertTrue(
                    np.where(blank[:, None, :, :, None], True, y == d[:, None]).all()
                )
                for i in [0, 1, n - 1]:
                    again = gaps.transfer(
                        d[i].astype("f") / 64, blank[i], f["mirror"][i]
                    )
                    np.testing.assert_array_equal(predict.pack(again), y[i])

    def test_scores(self):
        for tag, methods in [("", predict.METHODS), ("gap-", gaps.ALL)]:
            with (
                np.load(ROOT / (tag + "landmarks.npz")) as f,
                np.load(predict.PREVIOUS / "fill-distances.npz") as prev,
            ):
                np.testing.assert_array_equal(f["distance"][:7], prev["distance"])
                values = score.report(**dict(f), methods=methods)
                self.assertEqual(values, read(ROOT / (tag + "landmarks.json")))
                self.assertFalse(values["recovery"])
                self.assertTrue(values["retention"])
            for key in ["spair-", "clip-"]:
                stem = key + tag + "rgb"
                with np.load(ROOT / (stem + ".npz")) as f:
                    self.assertEqual(
                        score.rgb(f["units"].tolist(), f["values"], methods),
                        read(ROOT / (stem + ".json")),
                    )

    def test_sources(self):
        self.assertEqual(snapshot(), read(ROOT / "retention.json"))
        for stage, n in [("base", 379), ("lessons", 96)]:
            name = stage + "-sources.json"
            base = read(OLD / name)
            data = read(ROOT / name)
            self.assertEqual(base, read(LOCAL / name))
            self.assertEqual(base.keys(), data.keys())
            with (
                np.load(ROOT / (stage + "-mesh.npz")) as m,
                np.load(ROOT / (stage + ".npz")) as f,
            ):
                self.assertEqual(len(m["nodes"]), n)
                np.testing.assert_array_equal(m["words"], f["words"])
                np.testing.assert_array_equal(
                    f["params"][..., 7] > 0, f["bindings"] > 0
                )
                for nodes in m["nodes"]:
                    for mix in DRAWS:
                        self.assertGreater(inspect(lattice(nodes, mix))[1], 0)
            for w, poses in data.items():
                for a, b in zip(poses, base[w], strict=True):
                    x = np.array(a["agreement"])
                    ranks = ((x + x.transpose(1, 0, 2)) @ [0.35, 0.65]).sum(1) / 4
                    np.testing.assert_allclose(ranks, a["scores"])
                    order = sorted(
                        range(3),
                        key=lambda i, b=b, ranks=ranks: (
                            -ranks[i],
                            int(b["sources"][i]),
                        ),
                    )
                    self.assertEqual(order, a["order"])
                    for k in ["sources", "mirror"]:
                        self.assertEqual(a[k], [b[k][j] for j in order])
                    self.assertEqual(len(set(a["sources"])), 3)
                    self.assertGreater(a["min_weight"], 0)
                    self.assertLessEqual(a["max_weight"], 0.65)
                    self.assertGreater(a["min_triangle"], 0)
                    if stage == "lessons":
                        self.assertEqual(len(SET["lessons"][w]), 8)
                        self.assertTrue(set(a["sources"]) <= set(SET["lessons"][w]))

    def test_no_votes(self):
        with np.load(OLD / "without-votes.npz") as alt:
            for name in ["base.npz", "lessons.npz"]:
                with np.load(OLD / name) as old, np.load(LOCAL / name) as changed:
                    for field in old.files:
                        if field != "params":
                            np.testing.assert_array_equal(changed[field], old[field])
                    x, y = old["params"], changed["params"]
                    for w in np.unique(old["words"]):
                        j = old["words"] == w
                        np.testing.assert_array_equal(y[j][..., [0, 4, 5, 6]], alt[w])
                    np.testing.assert_array_equal(
                        x[..., [1, 2, 3, 7, 8]], y[..., [1, 2, 3, 7, 8]]
                    )

    def test_support(self):
        rows = read(ROOT / "evaluation.json")
        self.assertEqual(
            ownership.evaluate(rows, read(ROOT / "maps.json")),
            read(ROOT / "attribution.json"),
        )
        self.assertEqual(bounds.report(), read(ROOT / "bounds.json"))
        self.assertEqual(
            bands.summary(read(ROOT / "band-rows.json")), read(ROOT / "bands.json")
        )
        bank = shape.MODELS[2].vocabulary()
        with np.load(ROOT / "sites.npz") as bits:
            self.assertEqual(len(bits.files), 379)
            for w, poses in rows.items():
                for i, t in enumerate(poses["paths"]):
                    inside = surface(bank, w, i)
                    hits, known = unpack(bits, "paths", w, i, inside)
                    check(hits, known, inside, t["values"])

    def test_rivals(self):
        a = np.array([[True, False, False], [True, False, False]])
        b = np.array([[True, True, False], [False, True, False]])
        names, partition = rivals.lookup({"a": a, "b": b, "c": b}, "a")
        np.testing.assert_array_equal(partition[:, 0], [1, 0, 0, 0])
        np.testing.assert_array_equal(partition[:, 1], [0, 0.5, 0.5, 0])
        np.testing.assert_array_equal(partition[:, -1], [0, 0, 0, 1])
        np.testing.assert_array_equal(partition.sum(0), np.ones(7))
        self.assertEqual(names, [rivals.TARGET, "b", "c", rivals.OTHER])
        self.assertEqual(rivals.lookup({}, "a")[0], [rivals.UNKNOWN])
        records = read(ROOT / "rival-rows.json")
        self.assertEqual(rivals.summary(records), read(ROOT / "rivals.json"))
        evaluations = read(ROOT / "evaluation.json")
        for key, terms in records.items():
            for w, rows in terms.items():
                for row, t in zip(rows, evaluations[w][key], strict=True):
                    direct = np.array(t["bands"])
                    np.testing.assert_allclose(
                        sum(map(np.array, row.values())), np.ones(3)
                    )
                    np.testing.assert_allclose(
                        np.array(
                            [
                                row[k]
                                for k in (rivals.TARGET, rivals.OTHER, rivals.UNKNOWN)
                            ]
                        ).T,
                        direct[:, [0, 2, 3]],
                    )

    def test_manual(self):
        z = manual()
        other = translate(z, 1, 0, 8, -6)
        self.assertEqual(z["groups"][1]["parts"][1], other["groups"][1]["parts"][1])
        self.assertFalse(np.array_equal(decode(z), decode(other)))
        prompt = "a red boat left of a blue cat"
        for i in range(3):
            original = paint.plan(prompt, fit=i)
            self.assertFalse(
                np.array_equal(
                    decode(original),
                    decode(shape.MODELS[i].plan("boat left of cat", 23)),
                )
            )
            for j in (1, 2):
                bent = paint.plan(prompt, fit=i, subject=j, mix=[0.2, 0.65, 0.15])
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
        for root in [ROOT, LOCAL]:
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
        primary.TestContrastive.check_edits(self, suite, ROOT, NAMES)
        self.assertEqual(read(ROOT / "geometry.json")["preserved_reversals"], 100)

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generator.zip"
            bundle.pack(path)
            with ZipFile(path) as f:
                self.assertIsNone(f.testzip())
                for name in ("paths", "paths/local", "consensus"):
                    self.assertIn("run/" + name + "/base.npz", f.namelist())
                self.assertFalse(
                    any(
                        k.endswith(
                            (
                                ".png",
                                ".jpg",
                                ".zip",
                                "sites.npz",
                                "evaluation.json",
                                "-matches.json",
                                "-rows.json",
                            )
                        )
                        for k in f.namelist()
                    )
                )
