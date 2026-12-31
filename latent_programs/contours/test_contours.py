"""Training provenance, frozen prompts, spatial reversals and geometry replay."""

import hashlib
import io
import json
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from discovery.geometry import decode, edit
from discovery.review import SET, tasks

from . import focus
from .generate import ROOT, plan, vocabulary
from .solve import fit


def read(name):
    return json.loads((ROOT / name).read_text())


class TestContours(unittest.TestCase):
    def test_isolation(self):
        split = read("split.json")
        held = set(split["test_ids"])
        base = set(SET["train"])
        novel = SET["lessons"]
        lessons = set().union(*novel.values())
        self.assertEqual((len(base), len(lessons), len(held)), (6060, 128, 2932))
        self.assertFalse(held & (base | lessons))
        self.assertFalse(lessons & base)
        self.assertEqual(set(vocabulary(False)), set(SET["words"]))
        self.assertEqual(set(vocabulary()), set(SET["words"]) | set(novel))
        for phase in ["base", "lessons"]:
            for word, modes in read(phase + "-sources.json").items():
                self.assertEqual(len(modes), len(vocabulary()[word]))
                allowed = base if phase == "base" else set(novel[word])
                self.assertEqual(len(modes), len({m["sources"][0] for m in modes}))
                for m in modes:
                    self.assertEqual(len(set(m["sources"])), 3)
                    self.assertLessEqual(set(m["sources"]), allowed)
        r = read("retention.json")
        self.assertEqual(r["before"], r["after"])
        for name, sha in r["before"].items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), sha)

    def test_timing(self):
        self.assertEqual(fit(read("agreement.json")), read("profile.json"))
        with np.load(ROOT / "proposals.npz") as f:
            self.assertLessEqual(set(f["ids"]), set(read("split.json")["test_ids"]))
            ids = list(zip(f["ids"], f["names"], strict=True))
            self.assertEqual(len(set(ids)), len(ids))
            expected = read("localization.json")
            self.assertEqual(len(ids), expected["proposed"])
            self.assertEqual(f["fields"].shape, (len(ids), 5, 32, 4))
            self.assertEqual(len(read("matches.json")), expected["pairs"])

    def test_replay(self):
        jobs = tasks()
        for root, planner in [(ROOT, plan), (focus.ROOT, focus.plan)]:
            records = json.loads((root / "manifest.json").read_text())
            self.assertEqual(records.keys(), jobs.keys())
            with zipfile.ZipFile(root / "images.zip") as z:
                self.assertEqual(len(z.namelist()), 520)
                for key in jobs:
                    data = z.read(key + ".png")
                    self.assertEqual(
                        hashlib.sha256(data).hexdigest(), records[key]["sha256"]
                    )
                for kind in ["base", "novel", "pair"]:
                    key = next(k for k, v in jobs.items() if v[0] == kind)
                    _, terms, seed = jobs[key]
                    p = planner(" ".join(terms), seed)
                    expected = np.array(Image.open(io.BytesIO(z.read(key + ".png"))))
                    np.testing.assert_array_equal(decode(p), expected)
                    if kind == "base":
                        self.assertEqual(p, planner(" ".join(terms), seed, False))
                    self.assertEqual(
                        p["groups"][1:], plan(" ".join(terms), seed)["groups"][1:]
                    )

    def test_reversals(self):
        rows = SET["pairs"]
        for i in range(0, len(rows), 2):
            programs = [
                plan(f"{a} {rel} {b}", seed) for a, rel, b, seed in rows[i : i + 2]
            ]
            for j in range(1, 3):
                a, b = [p["groups"][j] for p in programs]
                self.assertEqual(a["parts"], b["parts"])
                self.assertNotEqual((a["x"], a["y"]), (b["x"], b["y"]))
            self.assertEqual(programs[0]["groups"][0], programs[1]["groups"][0])

    def test_local_edit(self):
        a = focus.plan("boat above cat", 23)
        b = edit(a, "parent", 1, 0, x=a["groups"][1]["x"] - 16)
        self.assertEqual(a["groups"][2], b["groups"][2])
        self.assertEqual(a["groups"][0], b["groups"][0])
        self.assertFalse(np.array_equal(decode(a), decode(b)))
        self.assertEqual(a, focus.plan("boat above cat", 23))

    def test_reference_coverage(self):
        ref = json.loads(Path("quality/reference.json").read_text())
        for filename in ["reference-results.json", "focus/reference-results.json"]:
            result = read(filename)
            self.assertEqual(len(result), 32)
            for r in result:
                self.assertIn("unsupported", r)
                with self.assertRaises(ValueError):
                    plan(ref["prompts"][r["row"] - 1]["text"], r["seed"])


if __name__ == "__main__":
    unittest.main()
