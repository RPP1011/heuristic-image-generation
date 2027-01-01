"""Cross-language behavior, independent edits, image-only decisions and replay."""

import json
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tabby.program import signal

from .catalog import ROOT, compact, factor
from .cli import save
from .library import Library
from .observe import Observer


class SharedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Library()
        cls.reader = Observer(cls.lib)

    def test_content_identity(self):
        source = self.lib.data.copy()
        version = source.pop("version")
        self.assertEqual(sha256(compact(source).encode()).hexdigest()[:16], version)
        self.assertEqual(
            {x["concept"] for x in self.reader.rows}, set(self.lib.concepts)
        )
        pairs = {(x["concept"], x["variant"]) for x in self.reader.rows}
        self.assertEqual(
            pairs, {(k, v) for k, c in self.lib.concepts.items() for v in c["variants"]}
        )
        self.assertTrue(np.all(np.max(self.reader.views[:, :, :, 3], axis=(1, 2)) > 0))

    def test_primitive(self):
        a, pose = factor([0, 0, 20, 0, 20, 10, 0, 10])
        b, pose2 = factor([4, 8, 4, -32, -16, -32, -16, 8])
        self.assertEqual(a, b)
        self.assertNotEqual(pose, pose2)

        def reconstruct(shape, pose):
            return (
                np.array(shape).reshape(-1, 2) @ np.array(pose[2:]).reshape(2, 2)
                + pose[:2]
            )

        np.testing.assert_allclose(
            reconstruct(b, pose2), [[4, 8], [4, -32], [-16, -32], [-16, 8]]
        )

    def test_controlled_pair_from_rgb(self):
        # Bypass the planner. Two independent placements, no filenames or labels at inference.
        z = {
            "vocabulary": self.lib.version,
            "instances": [
                {
                    "concept": "red_panda",
                    "size": 90,
                    "position": [64, 128],
                    "mirror": True,
                },
                {"concept": "red_panda", "size": 96, "position": [192, 128]},
            ],
        }
        im = signal(self.lib.expand(z)).round().astype("uint8")
        inferred, meta = self.reader.encode(im)
        self.assertEqual(meta["decision"], "matches")
        trace = meta["source"]["measurements"]
        for i, item in enumerate(inferred["instances"]):
            a, _, r, _ = trace[f"/instances/{i}"]["box"]
            self.assertLess(a, item["position"][0])
            self.assertGreater(r, item["position"][0])
        hits = sorted(inferred["instances"], key=lambda x: x["position"][0])
        self.assertEqual([x["concept"] for x in hits], ["red_panda"] * 2)
        self.assertEqual([x["mirror"] for x in hits], [True, False])
        self.assertTrue(
            all(
                abs(a["size"] - b["size"]) < 4
                for a, b in zip(hits, z["instances"], strict=True)
            )
        )
        # Only one occurrence gets a local edit. The sibling remains bit-exact.
        hits[0]["joints"] = {"right_head": {"turn_deg": 20}}
        edited = signal(self.lib.expand(inferred))
        del hits[0]["joints"]
        before = signal(self.lib.expand(inferred))
        np.testing.assert_array_equal(before[:, 128:], edited[:, 128:])
        self.assertGreater(np.abs(before - edited).sum(), 1000)

    def test_ambiguous_inputs(self):
        paper = np.full((128, 128, 3), 238, "uint8")
        solid = paper.copy()
        solid[20:90, 20:90] = 19
        disk = cv2.circle(paper.copy(), (64, 64), 31, (180, 33, 33), -1)
        noise = np.random.default_rng(30).integers(0, 255, paper.shape, dtype="u1")
        for im in [paper, solid, disk, noise]:
            z, m = self.reader.encode(im)
            self.assertEqual(z["instances"], [], m)
            self.assertEqual(m["decision"], "unknown")
            self.assertFalse(
                any(k.startswith("/instances/") for k in m["source"]["measurements"])
            )

    def test_replay(self):
        z = self.lib.plan("a striped bicycle and a red panda")["latent"]
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first"
            second = Path(tmp) / "second"
            save(first, self.lib, z)
            save(second, Library(), json.loads((first / "latent.json").read_bytes()))
            for name in ["scene.json", "tokens.json", "decoded.png"]:
                self.assertEqual(
                    (first / name).read_bytes(), (second / name).read_bytes()
                )
            with Image.open(first / "decoded.png") as im:
                self.assertEqual(im.size, (256, 256))

    def test_browser_parity(self):
        code = """import {readFileSync} from 'node:fs';
        import {render} from '../docs/renderer.mjs';
        const {bytes}=await render(JSON.parse(readFileSync(0,'utf8')),256);
        process.stdout.write(Buffer.from(bytes));"""
        for prompt in [
            "two red pandas on a branch",
            "a woman and a zebra",
            "a striped elephant and an orange bicycle",
            "sketch of a dog and an apple",
        ]:
            z = self.lib.plan(prompt)["latent"]
            z["instances"][-1].update(mirror=True, turn_deg=7)
            scene = self.lib.expand(z)
            raw = subprocess.check_output(
                ["node", "--input-type=module", "-e", code],
                input=compact(scene).encode(),
                cwd=ROOT,
            )
            js = np.frombuffer(raw, "uint8").reshape(256, 256, 4)[:, :, :3]
            self.assertLess(np.abs(signal(scene) - js).mean(), 4.0, prompt)
