"""Controls for the signed votes, nested attachments and independent edits."""

import json
import unittest

import cv2 as cv
import numpy as np

from tabby.program import transform

from .catalog import ROOT
from .coverage_study import combine, latent
from .feline import features, locate, score_pair, tables, unmirror
from .generalize_study import image
from .library import Library
from .object_shapes import search
from .room_rules import Pieces


class FelineTest(unittest.TestCase):
    def test_tables_have_no_identity_information(self):
        for w in tables():
            self.assertEqual(w.shape, (12, 12, 18))
            self.assertAlmostEqual(float(np.linalg.norm(w)), 1, places=2)
        self.assertEqual(
            len(
                json.loads((ROOT / "run/shared_vocab/cat_landmarks.json").read_bytes())
            ),
            25,
        )

    def test_flat_and_regular_texture_abstain(self):
        for gray in (
            np.zeros((120, 160), "u1"),
            np.broadcast_to(np.arange(160) % 10 < 5, (120, 160)).astype("u1") * 200,
        ):
            self.assertIsNone(locate(gray))
            self.assertTrue(np.isfinite(features(gray)).all())

    def test_flank_requires_two_boundaries(self):
        gray = np.full((80, 80), 80, "f")
        two = gray.copy()
        cv.fillPoly(two, [np.array([[67, 9], [64, 30], [46, 30]])], 220)
        one = gray.copy()
        one[:, 66:] = 220
        self.assertGreater(score_pair(two)[1][0], 40)
        self.assertLess(score_pair(one)[1][0], 10)

    def test_flip_exchanges_left_right_twice(self):
        p = {
            "center": [44, 26],
            "angle": 0.16,
            "votes": [1, 2, 3, 4, 5],
            "ears": [[1, 63, 10], [4, 68, 7]],
        }
        q = unmirror(p, 160)
        self.assertEqual(q["center"], [115, 26])
        self.assertEqual(q["votes"][:2], [2, 1])
        self.assertEqual(unmirror(q, 160), p)

    def test_nested_remap_skips_experiment(self):
        def piece(role, parent=None):
            item = {"role": role}
            if parent is not None:
                item["parent"] = parent
            return [item, [], role]

        rec = {
            "before": [piece("chair")],
            "tested": [
                piece("clock"),
                piece("cat"),
                piece("cat_head", 1),
                piece("ear", 2),
                piece("eye", 2),
                piece("window"),
                piece("window_pane", 5),
            ],
        }
        after = combine(rec, "after")
        self.assertEqual(
            [r[0]["role"] for r in after],
            ["window", "window_pane", "chair", "cat", "cat_head", "ear", "eye"],
        )
        self.assertEqual(
            [r[0].get("parent") for r in after], [None, 0, None, None, 3, 4, 4]
        )

    @unittest.skipUnless(
        (ROOT / "cache/inverse_frames/82568-frame.rgb.png").exists(),
        "requires local image",
    )
    def test_move_head_only(self):
        g = cv.cvtColor(image(82568, False), cv.COLOR_RGB2GRAY)
        items = Pieces(np.array(g.shape[1::-1]) * 4)
        search(g, items)
        rows = [(part, q / 4, info["rule"]) for part, q, info in items.rows]
        lib = Library()
        z = latent(list(g.shape[1::-1]), rows, lib.version)
        parts = z["structure"]["pieces"]
        head = next(j for j, p in enumerate(parts) if p.get("role") == "cat_head")
        cat = parts[head]["parent"]
        self.assertEqual(parts[cat]["role"], "cat")
        before = lib.expand(z)
        moved = lib.expand(lib.edit(z, "cat head", move=[8, 4]))
        changes = 0
        for j, p in enumerate(parts):
            key = f"environment.{j}"
            diff = transform(key, moved["groups"]) - transform(key, before["groups"])
            expected = j == head or p.get("parent") == head
            np.testing.assert_allclose(diff[:, 2], [8, 4, 0] if expected else [0, 0, 0])
            changes += expected
        self.assertEqual(changes, 5)
        self.assertNotIn("votes", json.dumps(z))
        self.assertIn("votes", items.rows[cat][2]["face"])
