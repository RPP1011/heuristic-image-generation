"""The active path must remain a single field all the way through the decoder."""

import hashlib
import json
import unittest
from copy import deepcopy
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from codec import render
from discovery.review import tasks
from tableau.grammar import parse

from .code import decode
from .data import ROOT
from .field import infer, solve
from .generate import constraints, plan
from .joint import posterior, prior, vocabulary
from .manual import hand_code, written
from .studio import EXAMPLES, row


class Planner(unittest.TestCase):
    def test_references(self):
        entities, order = parse(EXAMPLES[1], vocabulary())
        self.assertEqual(
            [(e.noun, e.color) for e in entities],
            [("airplane", "red"), ("airplane", "blue"), ("clock", "white")],
        )
        self.assertEqual(order, [(0, "above", 1), (2, "right", 0)])
        self.assertEqual(len(parse(EXAMPLES[2], vocabulary())[0]), 4)
        self.assertEqual(
            parse(
                "a bird is to the left of a boat. the boat is below the bird.",
                vocabulary(),
            )[1],
            [(0, "left", 1), (1, "below", 0)],
        )

    def test_reject(self):
        for s in (
            "a colorful boat",
            "a dog above the cat",
            "a car above a car. a bird below the car",
            "a car above a bird. a bicycle right of a tree",
            "a car above a bird. the car below the bird",
            "a dog. the dog above the dog",
            "a small large dog",
        ):
            with self.subTest(s=s), self.assertRaises(ValueError):
                constraints(s)

    def test_marginal(self):
        vocab = vocabulary()
        p, q = posterior([vocab["bird"], vocab["bear"]])
        self.assertAlmostEqual(p.sum(), 1)
        for v in q:
            self.assertTrue(np.allclose(v.sum(1), 1))
            self.assertGreater(np.ptp(v, axis=0).max(), 0.01)
        _, r = posterior([vocab["bird"], vocab["bear"]], True)
        for v in r:
            self.assertTrue(np.allclose(v, prior(v.shape[1])))

    def test_reject_bad_requests(self):
        for args in [("", 25), ("cat", -1), ("cat", 1.25), ("cat" * 200, 5)]:
            with self.assertRaises(ValueError):
                row(*args, "light")

    def test_no_renderer(self):
        with (
            patch(
                "discovery.geometry.raster", side_effect=AssertionError("layer path")
            ),
            patch("confluence.code.render", wraps=render) as emit,
        ):
            z = plan(EXAMPLES[0], 1049)
            self.assertEqual(list(z), ["tokens"])
            emit.assert_not_called()
            out = decode(z)
            emit.assert_called_once()
            self.assertEqual(out.shape, (256, 256, 3))
        with self.assertRaises(ValueError):
            decode({**z, "groups": []})

    def test_locality(self):
        z = hand_code()
        before = decode(z)
        z["tokens"][23][29] = [31, 0, 0, 0, 0]
        y, x = np.nonzero((before != decode(z)).any(2))
        self.assertEqual(len(x), 16)
        self.assertTrue((x // 4 == 29).all() and (y // 4 == 23).all())

    def test_written(self):
        for z in [
            {},
            {"tokens": [1]},
            {"tokens": np.zeros((64, 64, 5))},
            {"tokens": np.full((64, 64, 5), -1)},
        ]:
            with self.assertRaises(ValueError):
                decode(z)
        self.assertEqual(decode(infer(written("bear"))).shape, (256, 256, 3))

    def test_conflicting_evidence_commutes(self):
        p = written("zebra")
        p["nodes"][0]["y"] = p["nodes"][1]["y"]
        a = infer(p)
        p["nodes"].reverse()
        for g in p["nodes"]:
            g["points"].reverse()
        self.assertEqual(infer(p), a)

    def test_two_way(self):
        p = constraints(EXAMPLES[0], 1049)[0]
        x, h = solve(p)
        b = deepcopy(p)
        b["nodes"].pop()
        self.assertGreater(abs(solve(b)[1] - h).mean(), 0)
        p["ambient"] = (np.array(p["ambient"]) // 2).tolist()
        self.assertGreater(abs(solve(p)[0] - x).mean(), 0)

    def test_retention(self):
        data = json.loads((ROOT / "retention.json").read_text())
        self.assertEqual(data["before"], data["after"])
        for name, hexdigest in data["after"].items():
            with open(name, "rb") as f:
                self.assertEqual(
                    hashlib.file_digest(f, "sha256").hexdigest(), hexdigest
                )
        self.assertEqual(len(vocabulary(False)), 64)
        self.assertEqual(len(vocabulary()), 80)

    def test_archives(self):
        for folder in [ROOT, ROOT / "coupled"]:
            manifest = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(set(manifest), set(tasks()))
            with ZipFile(folder / "images.zip") as arc:
                self.assertEqual(len(arc.namelist()), 520)
                for key, (kind, words, seed) in tasks().items():
                    r = manifest[key]
                    self.assertEqual(
                        (r["kind"], r["terms"], r["seed"]), (kind, words, seed)
                    )
                    self.assertEqual(
                        hashlib.sha256(arc.read(key + ".png")).hexdigest(), r["sha256"]
                    )
        for name, n in [("triples", 960), ("edits", 320)]:
            with ZipFile(ROOT / (name + ".zip")) as arc:
                self.assertEqual(len(arc.namelist()), n)
                self.assertIsNone(arc.testzip())
        refs = json.loads((ROOT / "references.json").read_text())
        self.assertEqual(len(refs), 32)
        self.assertTrue(all("unsupported" in r for r in refs))

    def test_controls(self):
        rows = json.loads((ROOT / "triples.json").read_text())
        self.assertEqual(len(rows), 320)
        v = np.array([r["values"] for r in rows])
        self.assertTrue((v[:, [0, 1, 3, 4]] == 1).all())
        self.assertTrue((v[:, -2:] == 0).all())
        self.assertEqual((v[:, 6] > 0).sum(), 194)
        stats = json.loads((ROOT / "stats.json").read_text())
        np.testing.assert_allclose(stats["totals"], v.sum(0))
