"""Checks on stored competition scores, support, edits, retention and replay."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from affinity.generate import translate
from contrastive import test_contrastive as primary
from discovery.geometry import decode
from discovery.review import SET, tasks
from paths import rivals
from seams.test_seams import manual

from . import bundle, paint, partition, score, shape
from .data import FIXED, METHODS, PANELS, ROOT
from .fit import snapshot
from .render import NAMES


def read(p):
    return json.loads(p.read_bytes())


class TestClaims(unittest.TestCase):
    def test_operator(self):
        rgb = np.zeros((64, 64, 3), "u1")
        rgb[:, 32:] = 255
        seeds = np.zeros((2, 32, 32))
        seeds[0] = 1
        seeds[1, 16, 15] = 1
        f = partition.diffuse(partition.operator(rgb), seeds)
        np.testing.assert_allclose(f[0], 1, atol=1e-6)
        np.testing.assert_allclose(f.mean((1, 2)), 1, atol=1e-6)
        self.assertTrue((f > 0).all())
        self.assertGreater(f[1, 16, 14], f[1, 16, 16])
        image = np.ones((48, 48), "f")
        self.assertIs(partition.shrink(image, np.ones((32, 32), bool)), image)

    def test_competition(self):
        seen = set()
        for split in ["sources", *PANELS]:
            with np.load(ROOT / (split + ".npz")) as f:
                self.assertEqual(f["methods"].tolist(), METHODS)
                ids = set(f["ids"])
                self.assertTrue(seen.isdisjoint(ids))
                seen |= ids
                t = f["terms"]
                np.testing.assert_array_equal(t[:, 0], f["words"])
                fields = f["scores"][:, -1]
                values = f["claims"]
                rivals_present = t[:, 1:] != ""
                rival = np.where(
                    rivals_present[:, :, None, None], values[:, 1:], -128
                ).max(1)
                rival[~rivals_present.any(1)] = 0
                np.testing.assert_array_equal(fields, values[:, 0].astype("i2") - rival)
                before, after, dropped = (
                    np.unpackbits(f["masks"], axis=-1)
                    .astype(bool)
                    .transpose(1, 0, 2, 3)
                )
                self.assertTrue((dropped.sum((1, 2)) * 2 <= before.sum((1, 2))).all())
                if split != "sources":
                    np.testing.assert_array_equal(after, before & ~dropped)
                for i in range(0, len(fields), 17):
                    np.testing.assert_array_equal(
                        partition.withdraw(
                            before[i], fields[i], rivals_present[i].sum()
                        ),
                        dropped[i],
                    )

    def test_score(self):
        for split in PANELS:
            self.assertEqual(
                score.comparison(read(ROOT / (split + "-rows.json"))),
                read(ROOT / (split + "-scores.json")),
            )
        self.assertEqual(
            score.audit(read(ROOT / "evaluation.json"), read(ROOT / "maps.json")),
            read(ROOT / "audit.json"),
        )
        self.assertEqual(
            rivals.summary(read(ROOT / "rival-rows.json")), read(ROOT / "rivals.json")
        )

    def test_retention(self):
        self.assertEqual(snapshot(), read(ROOT / "retention.json"))
        for model in shape.MODELS:
            self.assertEqual(
                set(model.vocabulary()), set(SET["words"]) | set(SET["lessons"])
            )
            for poses in model.vocabulary().values():
                for state, _, ids in poses:
                    np.testing.assert_array_equal(state[..., 7] > 0, ids > 0)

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
        for root in [ROOT, FIXED]:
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
                for name in ("claims", "claims/fixed", "paths/local"):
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
