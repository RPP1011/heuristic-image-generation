"""Editable subdivisions, evidence isolation, replay, and blind transfer checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .cli import save
from .face_study import boundary_probe
from .face_transfer import fit, predict, probe
from .faces import attach
from .grounding import locate, read_source, source_map
from .library import Library
from .observe import frame
from .overlay import chart
from .residual import evidence_mask, reverse_map


class FaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Library()

    def setUp(self):
        rgb = np.full((80, 120, 3), 45, np.uint8)
        rgb[:, 60:] = 210
        self.rgb = rgb

    def start(self, rgb, old=False):
        z = {"vocabulary": self.lib.version, "instances": [], "structure": {}}
        view, offset = frame(rgb)
        h, w = rgb.shape[:2]
        trace = {}
        if old:
            z["structure"]["panels"] = [{"position": [48, 96], "size": [32, 32]}]
            trace["/structure/panels/0"] = {"box": [32, 36, 64, 68]}
        source = source_map(rgb, [0, 0, w, h], view, offset, trace, z)
        return z, source

    def test_no_root_or_blanket_credit(self):
        flat = self.rgb.copy()
        flat[:] = 81
        z, s = self.start(flat)
        with self.assertRaisesRegex(ValueError, "Photo differs"):
            attach(self.rgb, z, s)
        with self.assertRaisesRegex(ValueError, "budget"):
            attach(flat, z, s, 257)
        attach(flat, z, s)
        self.assertEqual(z["structure"], {})
        self.assertTrue(reverse_map(s).all())
        z, s = self.start(self.rgb)
        s["measurements"]["old"] = {"box": [0, 0, 120, 80]}
        self.assertEqual(attach(self.rgb, z, s)["cells"], 0)

    def test_hidden_blocks_never_choose_geometry_or_acceptance(self):
        y, x = np.indices(self.rgb.shape[:2])
        held = (x // 4 + 2 * (y // 4)) % 5 == 0
        z, s = self.start(self.rgb)
        results = attach(self.rgb, z, s, 128)
        self.assertEqual(results["unclaimed"], 0)
        self.assertEqual(
            z["structure"],
            {
                "view": [256, 171],
                "cuts": [[1, 0, 16]],
                "faces": [{"cell": 2}, {"cell": 3}],
            },
        )
        other = self.rgb.copy()
        other[held] = [201, 23, 36]
        changed, t = self.start(other)
        score = attach(other, changed, t, 128)
        self.assertEqual(z, changed)
        self.assertEqual(score["hits"], 0)
        np.testing.assert_array_equal(held, reverse_map(t))
        self.assertNotIn("spans", str(z))
        self.assertNotIn("rgb", str(z))
        with self.assertRaisesRegex(ValueError, "ordinary"):
            attach(other, changed, t, 128)

    def test_disjoint_measurements_and_editable_replay(self):
        z, s = self.start(self.rgb, True)
        free = reverse_map(s)
        attach(self.rgb, z, s)
        covered = ~free
        for i, _ in enumerate(z["structure"]["faces"]):
            measurement = s["measurements"][f"/structure/faces/{i}"]
            mask = evidence_mask(s["size"], measurement)
            self.assertEqual(measurement["pixels"], mask.sum())
            self.assertFalse((mask & covered).any())
            covered |= mask
        self.assertTrue(covered.all())
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "first"
            edited = Path(tmp) / "second"
            replay = Path(tmp) / "replay"
            photo = Path(tmp) / "test.png"
            Image.fromarray(self.rgb).save(photo)
            save(original, self.lib, z, source=s)
            save(replay, self.lib, z)
            self.assertEqual(
                (replay / "decoded.png").read_bytes(),
                (original / "decoded.png").read_bytes(),
            )
            self.assertFalse((replay / "source.json").exists())
            first = original / "latent.json"
            prev = locate(first, self.lib, "face_1")
            self.assertEqual(
                prev["coverage_before_surfaces"]["unmapped"], int(free.sum())
            )
            self.assertLess(
                prev["selected_coverage"]["mapped"], prev["coverage"]["mapped"]
            )
            chart(prev, photo)
            chart(locate(first, self.lib), photo)
            moved = self.lib.edit(z, "cell 2", move=[-12, 0])
            save(edited, self.lib, moved, source=read_source(first, z))
            now = locate(edited / "latent.json", self.lib, "surface 1")
            self.assertEqual(
                prev["entities"][0]["evidence"], now["entities"][0]["evidence"]
            )
            self.assertNotEqual(
                (edited / "decoded.png").read_bytes(),
                (original / "decoded.png").read_bytes(),
            )

    def test_polarity_probe_and_hidden_third(self):
        rgb = self.rgb[:, :118]
        rgb = rgb.copy()
        rgb[:, 59:] = 210
        z, s = self.start(rgb)
        free = reverse_map(s)
        attach(rgb, z, s)
        correct = boundary_probe(rgb, s, z["structure"], free)
        self.assertGreater(correct["strong"], 0)
        self.assertEqual(correct["strong"], correct["correct"])
        z["structure"]["cuts"][0][1] += 16
        self.assertEqual(boundary_probe(rgb, s, z["structure"], free)["correct"], 0)
        left, right, center = probe(self.rgb)
        other = self.rgb.copy()
        other[:, 40:80] = 121
        self.assertNotEqual(center, 0)
        self.assertEqual(probe(other), (left, right, 0))
        counts = fit(np.array([[left, right, center], [2, 1, 4]]))
        for p in predict(counts, np.array([left, 0]), np.array([right, 24])).values():
            np.testing.assert_allclose(p.sum(-1), 1)
