"""Test the full result records and replay new inputs without the training data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from discovery.geometry import decode, edit
from discovery.review import SET, tasks
from framing import generate as previous
from framing.scale import area, points
from seams.test_seams import manual

from . import contact, generate, mean, shuffled
from .bundle import pack
from .data import ROOT
from .place import MODES, PERM
from .score import energy, evaluate, metrics, relation
from .solve import fit


def read(path):
    return json.loads(path.read_text())


class TestLayout(unittest.TestCase):
    def test_split_and_fit(self):
        ids = set(read(ROOT / "split.json")["test_ids"])
        self.assertEqual(len(ids), 2932)
        self.assertEqual(set(read(ROOT / "mentions.json")), ids)
        self.assertTrue(set(read(ROOT / "test.json")["matched"]) <= ids)
        self.assertFalse(ids.intersection(SET["train"]))
        for lesson in SET["lessons"].values():
            self.assertFalse(ids.intersection(lesson))
        for stage in [
            "contours",
            "affinity",
            "gestures",
            "seams",
            "referents",
            "backdrops",
        ]:
            self.assertFalse(
                ids.intersection(read(Path("run", stage, "split.json"))["test_ids"])
            )
        counts = read(ROOT / "counts.json")
        self.assertTrue(set(counts) <= set(SET["train"]))
        data = read(ROOT / "measurements.json")
        self.assertEqual(sum(counts.values()), len(data["pairs"]))
        words = read(ROOT / "words.json")
        self.assertEqual(words, sorted(SET["words"]))
        measured = {(words[i], words[j]) for i, j, *_ in data["pairs"]}
        self.assertEqual(measured, set(map(tuple, read(ROOT / "terms.json")["seen"])))
        held = {tuple(sorted([a, b])) for a, _, b, _ in SET["pairs"]}
        self.assertEqual(len(held), 100)
        self.assertFalse(measured & held)
        self.assertEqual(fit(data), read(ROOT / "weights.json"))
        self.assertEqual(sorted(PERM.tolist()), list(range(64)))

    def test_scoring(self):
        target = np.array([[0.2, 0.125, 0.75], [0.1, 0.625, 0.25]])
        draws = np.tile(target, (4, 3, 1, 1))
        x, _ = metrics(draws, target)
        np.testing.assert_array_equal(x[:, :5], [[0, 0, 0, 1, 0]] * 3)
        self.assertEqual(relation(target), "left of")
        self.assertIsNone(relation(np.stack([target[0], target[0]])))
        self.assertEqual(energy(np.array([[[1]], [[3]]]), 2).item(), 0.5)
        with np.load(ROOT / "predictions.npz") as arc:
            self.assertEqual(arc["values"].shape, (2016, 4, 4, 4, 2, 3))
            self.assertEqual(arc["seeds"].tolist(), SET["seeds"])
            result = evaluate(read(ROOT / "test.json"), arc)
        self.assertEqual(json.loads(json.dumps(result)), read(ROOT / "scores.json"))

    def test_table_matches_planner(self):
        with np.load(ROOT / "predictions.npz") as arc:
            values = arc["values"]
            for index, seed_index in [(0, 0), (1475, 3), (2015, 1)]:
                a, b = arc["pairs"][index]
                s = int(arc["seeds"][seed_index])
                for j, rel in enumerate(arc["relations"]):
                    prompt = f"{a} {rel} {b}"
                    for k, mode in enumerate(MODES):
                        z = generate.plan(prompt, s, False, mode=mode)
                        if mode == "prior":
                            self.assertEqual(z, previous.plan(prompt, s))
                        actual = [
                            [area(g), *(points(g).mean(0) / 256)]
                            for g in z["groups"][1:]
                        ]
                        np.testing.assert_allclose(
                            actual, values[index, seed_index, j, k], rtol=0, atol=1e-7
                        )

    def test_visibility_and_edits(self):
        cases = read(ROOT / "rows.json")
        shifted = read(contact.ROOT / "rows.json")
        self.assertEqual(set(cases), set(shifted))
        for k, row in shifted.items():
            old = cases[k]["joint"]
            before, after = row["values"]
            self.assertEqual(before[:12], old["values"])
            self.assertEqual((after[0], after[4]), (1, 0))
            self.assertLessEqual(after[11], before[11])
            self.assertEqual(
                [g[2:] for g in row["frames"]], [g[2:] for g in old["frames"]]
            )
            if before[11] <= 0.04:
                self.assertEqual(row["frames"], old["frames"])
        z = manual()
        updated = edit(z, "one", 1, 0, x=7)
        self.assertEqual(z["groups"][1]["parts"][1], updated["groups"][1]["parts"][1])
        changed = (decode(z) != decode(updated)).any(-1)
        self.assertTrue(changed[:, :65].any())
        self.assertFalse(changed[:, 65:].any())
        a = next(iter(SET["lessons"]))
        prompt = f"{a} above {SET['words'][0]}"
        with self.assertRaises(ValueError):
            generate.plan(prompt, lessons=False)
        pair = contact.plan(prompt)
        self.assertEqual(pair, contact.plan(prompt))
        for old, new in zip(
            generate.plan(prompt)["groups"], pair["groups"], strict=True
        ):
            self.assertEqual(old["parts"], new["parts"])

    def test_archives(self):
        prior = read(previous.ROOT / "manifest.json")
        suite = tasks()
        for m in (mean, shuffled, generate, contact):
            manifest = read(m.ROOT / "manifest.json")
            self.assertEqual(set(manifest), set(suite))
            attempts = read(m.ROOT / "reference-results.json")
            self.assertEqual(len(attempts), 32)
            self.assertTrue(all("unsupported" in v for v in attempts))
            with ZipFile(m.ROOT / "images.zip") as arc:
                self.assertEqual(len(arc.namelist()), 520)
                for key, (kind, _, _) in suite.items():
                    self.assertEqual(
                        hashlib.sha256(arc.read(key + ".png")).hexdigest(),
                        manifest[key]["sha256"],
                    )
                    if kind != "pair":
                        self.assertEqual(prior[key], manifest[key])

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.zip"
            pack(path)
            with ZipFile(path) as arc:
                self.assertIsNone(arc.testzip())
                self.assertFalse(
                    any(
                        n.endswith(
                            (
                                "test.json",
                                "measurements.json",
                                "challenge.json",
                                ".png",
                                ".jpg",
                                ".zip",
                            )
                        )
                        for n in arc.namelist()
                    )
                )
                self.assertEqual(
                    json.loads(arc.read("run/layout/weights.json")),
                    read(ROOT / "weights.json"),
                )
