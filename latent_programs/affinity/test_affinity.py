"""Validate all data boundaries, bindings, edits and archive replays."""

import hashlib
import io
import json
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from discovery.geometry import decode, written
from discovery.review import SET, tasks

from .features import describe, pair_features
from .generate import ROOT, plan, translate, vocabulary
from .solve import fit


def read(name):
    return json.loads((ROOT / name).read_text())


class Affinity(unittest.TestCase):
    def test_isolation(self):
        split = read("split.json")
        videos = split["clips"]
        self.assertFalse(videos["fit"].keys() & videos["test"].keys())
        self.assertEqual(videos["test"].keys(), read("motion.json")["clips"].keys())
        self.assertEqual(videos["fit"].keys(), read("fit-counts.json").keys())
        self.assertEqual(fit(read("moments.json")), read("weights.json"))
        held = set(split["test_ids"])
        self.assertEqual(len(held), 2932)
        self.assertFalse(
            held
            & set(json.loads(Path("run/contours/split.json").read_text())["test_ids"])
        )
        self.assertFalse(held & set(SET["train"]))
        self.assertFalse(held & set().union(*SET["lessons"].values()))
        with np.load(ROOT / "proposals.npz") as f:
            self.assertLessEqual(set(f["ids"]), held)
            self.assertEqual(len(f["ids"]), read("localization.json")["proposed"])
            self.assertEqual(
                len(set(zip(f["ids"], f["names"], strict=True))), len(f["ids"])
            )
            self.assertEqual(
                f["methods"].tolist(), read("localization.json")["methods"]
            )

    def test_endpoints(self):
        rgb = np.random.default_rng(15).integers(256, size=(89, 128, 3), dtype="uint8")
        field = describe(rgb)
        a = np.array([[2, 7], [64, 68], [9, 12]])
        b = np.array([[77, 36], [7, 4], [127, 88]])
        forward = pair_features(field, a, b)
        np.testing.assert_allclose(
            forward, pair_features(field, b, a), rtol=1e-5, atol=1e-6
        )
        self.assertTrue(np.isfinite(forward).all())

    def test_weights(self):
        r = read("retention.json")
        self.assertEqual(r["before"], r["after"])
        for name, digest in r["before"].items():
            self.assertEqual(
                hashlib.sha256(Path(name).read_bytes()).hexdigest(), digest
            )
        self.assertEqual(set(vocabulary(False)), set(SET["words"]))
        self.assertEqual(set(vocabulary()), set(SET["words"]) | set(SET["lessons"]))
        for phase in ["base", "lessons"]:
            for word, rows in read(phase + "-sources.json").items():
                allowed = set(SET["train"] if phase == "base" else SET["lessons"][word])
                for (_, _, ids), record in zip(vocabulary()[word], rows, strict=True):
                    self.assertLessEqual(set(record["sources"]), allowed)
                    self.assertEqual(len(set(record["sources"])), 3)
                    self.assertEqual(int(ids.max()), record["regions"])
                    self.assertGreater(record["min_weight"], 0)
                    self.assertLess(record["max_weight"], 1)

    def test_edit(self):
        z = plan("boat above cat", 23)
        g = z["groups"][1]
        self.assertEqual(len(g["regions"]), len(g["parts"]))
        linked = translate(z, 1, 0, 12, -6)
        self.assertEqual(translate(linked, 1, 0, -12, 6), z)
        self.assertEqual(z["groups"][2], linked["groups"][2])
        with self.assertRaises(ValueError):
            translate(written(), 0, 0, 5, 6)
        with self.assertRaises(ValueError):
            translate(z, 0, 0, 5, 6)
        same = plan("boat below cat", 23)
        self.assertEqual(same["groups"][1]["parts"], g["parts"])
        self.assertEqual(same["groups"][1]["regions"], g["regions"])

    def test_written(self):
        # The author can bind cells directly without invoking a planner.
        z = written()
        z["groups"][0]["regions"] = [7, 7]
        moved = translate(z, 0, 0, 6, -8)
        self.assertEqual(moved["groups"][1], z["groups"][1])
        for i in range(2):
            p = z["groups"][0]["parts"][i]
            q = moved["groups"][0]["parts"][i]
            self.assertEqual(q, {**p, "x": p["x"] + 6, "y": p["y"] - 8})
        before, after = decode(z), decode(moved)
        self.assertTrue((before != after).any())
        np.testing.assert_array_equal(before[:, 96:], after[:, 96:])

    def test_frozen_suite(self):
        jobs = tasks()
        manifest = read("manifest.json")
        edits = read("edits.json")
        self.assertEqual(len(jobs), 520)
        self.assertEqual(manifest.keys(), jobs.keys())
        self.assertEqual(edits.keys(), jobs.keys())
        with (
            zipfile.ZipFile(ROOT / "images.zip") as raw,
            zipfile.ZipFile(ROOT / "edited.zip") as moved,
        ):
            self.assertEqual(raw.namelist(), moved.namelist())
            self.assertEqual(len(raw.namelist()), 520)
            for k in jobs:
                self.assertEqual(
                    hashlib.sha256(raw.read(k + ".png")).hexdigest(),
                    manifest[k]["sha256"],
                )
            for kind in ["base", "novel", "pair"]:
                k = next(k for k, row in jobs.items() if row[0] == kind)
                _, terms, seed = jobs[k]
                z = plan(" ".join(terms), seed)
                if kind == "base":
                    self.assertEqual(z, plan(" ".join(terms), seed, False))
                for arc, p in [
                    (raw, z),
                    (moved, translate(z, 1, edits[k]["index"], 8, -6)),
                ]:
                    np.testing.assert_array_equal(
                        decode(p),
                        np.array(Image.open(io.BytesIO(arc.read(k + ".png")))),
                    )
        self.assertEqual(len(read("reference-results.json")), 32)
        self.assertTrue(all("unsupported" in r for r in read("reference-results.json")))


if __name__ == "__main__":
    unittest.main()
