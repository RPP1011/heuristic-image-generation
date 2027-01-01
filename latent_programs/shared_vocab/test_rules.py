"""Rules must localize a label without reading a classifier, label list or room guide."""

import unittest
from unittest.mock import patch

import numpy as np

from tabby.program import transform
from vocab_evidence import rank, summarize

from .catalog import ROOT
from .frames import outline_encoding
from .grounding import bind_source, pointer
from .library import Library
from .observe import Observer, read_image
from .room_rules import folds, segment, wristband


class RuleTest(unittest.TestCase):
    def test_global_support(self):
        latent = {
            "instances": [{"concept": "cat"}, {"concept": "dog"}],
            "structure": {
                "pieces": [
                    {"role": "person"},
                    {"role": "forearm", "parent": 0},
                    {"role": "wristband", "parent": 1},
                ]
            },
        }
        source = {
            "size": [12, 10],
            "content_box": [1, 0, 11, 10],
            "measurements": {
                "/instances/0": {"box": [1, 0, 3, 2]},
                "/instances/1": {"box": [0, 0, 12, 10], "unverified": True},
                "/structure/pieces/0": {"spans": [[2, 1, 11]]},
                "/structure/pieces/1": {"spans": [[3, 1, 7]]},
                "/structure/pieces/2": {"spans": [[4, 2, 4]], "uncertain": True},
            },
        }
        summary = summarize(latent, source)
        self.assertEqual(
            summary["top_five"],
            {"person": 0.18, "forearm": 0.08, "cat": 0.04, "wristband": 0.02},
        )
        self.assertTrue(summary["labels"]["wristband"]["uncertain"])
        self.assertFalse(summary["used_for_placement"])
        self.assertEqual(len(summary["labels"]["person"]["paths"]), 3)

    def test_public_rank_abstains_and_uses_local_evidence(self):
        with patch.dict("sys.modules", {"vocab_evidence.legacy": None}):
            self.assertEqual(rank(np.full((96, 128, 3), 120, "u1")), {})
            lib = Library()
            obs = Observer(lib)
            view = next(
                im
                for row, im in zip(obs.rows, obs.views, strict=True)
                if row["concept"] == "red_panda" and "part" not in row
            )
            self.assertEqual(list(rank(view[:, :, :3])), ["red_panda"])
            with self.assertRaises(ValueError):
                rank(np.zeros((12, 12), "u1"))

    def test_support_requires_transverse_contact(self):
        def strip(x, y, w, h):
            return np.column_stack(np.where(np.ones((h, w))))[:, ::-1] + [x, y]

        arm = strip(20, 33, 40, 14)
        fingers = strip(65, 34, 17, 12)
        image = np.zeros((80, 110, 3), "u1")
        for p in (arm, fingers):
            image[tuple(p[:, ::-1].T)] = [120, 70, 35]

        def check(p):
            sample = image.copy()
            sample[tuple(p[:, ::-1].T)] = 210
            return wristband(
                sample,
                arm,
                fingers,
                np.array([60.0, 40.0]),
                np.array([1.0, 0.0]),
                14,
                {},
            )

        self.assertIsNotNone(check(strip(61, 34, 3, 12)))
        self.assertIsNone(check(strip(55, 40, 12, 3)))
        self.assertIsNone(check(strip(71, 34, 3, 12)))

    def test_folds_and_negative_controls(self):
        gray = np.full((240, 320), 100, "u1")
        for x in (44, 202):
            for y in range(x, x + 45, 8):
                gray[:134, y : y + 4] = 140
        self.assertFalse(list(folds(gray)))
        gray[:130, 89:202] = 245
        self.assertEqual(len(list(folds(gray))), 2)
        gradient = np.tile(np.arange(256, dtype="u1"), (200, 1))
        self.assertEqual(segment(np.repeat(gradient[..., None], 3, axis=2), [])[0], [])
        with self.assertRaisesRegex(ValueError, "guide"):
            outline_encoding(np.zeros((64, 64, 3), "u1"), "v", {}, rules=True)

    @unittest.skipUnless(
        (ROOT / "cache/workstation/44138.jpg").exists(), "Local RGB example"
    )
    def test_room_and_local_edit(self):
        lib = Library()
        image = read_image(ROOT / "cache/workstation/44138.jpg")
        with patch.dict("sys.modules", {"vocab_evidence.legacy": None}):
            z, m = Observer(lib).encode(image, evidence=True)
        roles = [p.get("role") for p in z["structure"]["pieces"]]
        self.assertEqual(roles.count("wall"), 2)
        self.assertEqual(roles.count("curtain"), 2)
        self.assertLessEqual(
            {"plant", "chair", "person", "forearm", "hand", "wristband"}, set(roles)
        )
        self.assertEqual(m["decision"], "rules")
        report = lib.describe(z)
        source = bind_source(m["source"], z, report["entities"])
        band = next(row for row in source["entities"] if row["role"] == "wristband")
        self.assertTrue(band["evidence"]["uncertain"])
        self.assertEqual(band["source"], "rules")
        self.assertEqual(lib.resolve(z, "watch")["id"], band["id"])
        self.assertEqual(band["parent"], lib.resolve(z, "forearm")["id"])
        self.assertEqual(
            m["global_evidence"]["labels"]["wristband"]["paths"],
            [pointer(band)],
        )
        moved = lib.expand(lib.edit(z, "forearm", move=[8, -8]))
        for i, role in enumerate(roles):
            key = f"environment.{i}"
            before = transform(key, report["scene"]["groups"])[:, 2]
            after = transform(key, moved["groups"])[:, 2]
            np.testing.assert_allclose(
                after - before,
                [8, -8, 0] if role in {"forearm", "hand", "wristband"} else [0, 0, 0],
            )
        self.assertFalse(set(z) - {"vocabulary", "instances", "structure"})
        self.assertTrue(
            all(
                set(p) <= {"role", "form", "parent", "outline"}
                for p in z["structure"]["pieces"]
            )
        )
