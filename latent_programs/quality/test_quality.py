import hashlib
import io
import json
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from discovery.geometry import decode, edit, written
from discovery.review import SET, tasks

from .generate import ROOT, plan, vocabulary
from .restore import apply, table
from .solve import fit


class Quality(unittest.TestCase):
    def test_sources(self):
        original = set(SET["train"])
        lessons = SET["lessons"]
        for prefix in ["base", "lessons"]:
            audits = json.loads((ROOT / f"{prefix}-sources.json").read_text())
            self.assertEqual(
                set(audits), set(SET["words"] if prefix == "base" else lessons)
            )
            for word, modes in audits.items():
                self.assertEqual(len(modes), 2)
                allowed = original if prefix == "base" else set(lessons[word])
                for m in modes:
                    self.assertEqual(len(set(m["sources"])), 3)
                    self.assertTrue(set(m["sources"]) <= allowed)
        self.assertFalse(set(lessons) & set(vocabulary(False)))
        before = json.loads((ROOT / "retention.json").read_text())
        self.assertEqual(before["before"], before["after"])
        for file, sha in before["before"].items():
            self.assertEqual(hashlib.sha256(Path(file).read_bytes()).hexdigest(), sha)

    def test_replay(self):
        jobs = tasks()
        index = json.loads((ROOT / "manifest.json").read_text())
        with (
            zipfile.ZipFile(ROOT / "images.zip") as z,
            zipfile.ZipFile(ROOT / "filter/images.zip") as f,
        ):
            self.assertEqual(len(z.namelist()), 520)
            self.assertEqual(set(z.namelist()), set(f.namelist()))
            for key in jobs:
                png = z.read(key + ".png")
                self.assertEqual(hashlib.sha256(png).hexdigest(), index[key]["sha256"])
            for kind in ["base", "novel", "pair"]:
                key = next(k for k, row in jobs.items() if row[0] == kind)
                _, terms, seed = jobs[key]
                program = plan(" ".join(terms), seed)
                if kind == "base":
                    self.assertEqual(program, plan(" ".join(terms), seed, False))
                for use, archive in [(False, z), (True, f)]:
                    if use:
                        program["readout"] = "phase5"
                    expected = np.array(
                        Image.open(io.BytesIO(archive.read(key + ".png")))
                    )
                    np.testing.assert_array_equal(decode(program), expected)

    def test_filter_fit(self):
        info = json.loads((ROOT / "filter/training.json").read_text())
        self.assertTrue(set(info["ids"]) <= set(SET["train"]))
        self.assertEqual(
            fit(info), json.loads((ROOT / "filter/weights.json").read_text())
        )
        self.assertFalse(table().sum(-1).any())
        flat = np.full((32, 32, 3), [211, 38, 113], dtype="uint8")
        np.testing.assert_array_equal(apply(flat), flat)
        p = written()
        a = decode(p)
        b = decode(edit(p, "one", 0, 0, angle=36))
        mask = cv2.dilate(
            np.any(a != b, axis=2).astype("uint8"), np.ones((5, 5), "uint8")
        )
        self.assertFalse(np.any(apply(a)[mask == 0] != apply(b)[mask == 0]))
        with self.assertRaises(ValueError):
            decode({**p, "readout": "invalid"})

    def test_no_prompt_shortcut(self):
        refs = json.loads((ROOT / "reference-results.json").read_text())
        self.assertEqual(len(refs), 32)
        for r in refs:
            self.assertIn("unsupported", r)
        with self.assertRaises(ValueError):
            plan(
                "A tabby cat sleeping in a patch of sunlight on a window seat, photorealistic.",
                1049,
            )

    def test_split(self):
        used = set(SET["train"]) | {
            uid for batch in SET["lessons"].values() for uid in batch
        }
        for path, n in [
            ("validation.npz", 400),
            ("ceiling.npz", 120),
            ("filter/reconstruction.npz", 120),
        ]:
            with np.load(ROOT / path) as f:
                ids = set(f["ids"])
            self.assertEqual(len(ids), n)
            self.assertFalse(used & ids)
            used.update(ids)


if __name__ == "__main__":
    unittest.main()
