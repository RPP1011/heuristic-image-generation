"""Duplicate suppression, ownership and competing shapes in image-only inference."""

import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tabby.program import transform

from . import feline, profile_shape
from .audit_profiles import match
from .catalog import ROOT
from .coverage_study import latent
from .generalize_study import image, splits
from .library import Library
from .object_shapes import PROFILE_RULE, layer, search
from .relative_shape import grid, rules, votes
from .room_rules import Pieces


class RecurringHeads(unittest.TestCase):
    def test_keep_distinct_peaks(self):
        def response(x, s):
            return {"score": s, "center": [x, 20.0], "size": 24}

        detections = [response(32, 4.1), response(87, 4.0), response(33, 4.3)]
        self.assertEqual(
            [v["center"][0] for v in feline.distinct(detections)], [33, 87]
        )
        weights = np.zeros((12, 12, 18), "f")
        scores = np.zeros((12, 35), "f")
        scores[4, 3] = 1.93
        scores[4, 26] = 1.92
        with (
            patch.object(feline, "pyram", return_value=[(weights, 24)]),
            patch.object(feline.cv2, "matchTemplate", return_value=scores),
            patch.object(
                feline, "verify_peak", side_effect=lambda g, s, x, *rest: response(x, s)
            ),
        ):
            self.assertEqual(
                len(list(feline.local_peaks(np.zeros((80, 120), "u1")))), 2
            )

    def test_six_peaks_pass_independently(self):
        grid = np.zeros((25, 60, 8), "f")
        scores = np.zeros((13, 48), "f")
        scores[6, 3:48:8] = 5.2
        gray = np.zeros((120, 160), "u1")
        with (
            patch.object(profile_shape, "pyramid", return_value=[(grid, 12)]),
            patch.object(profile_shape.cv2, "matchTemplate", return_value=scores),
            patch("shared_vocab.relative_shape.votes", return_value=np.zeros(160)),
        ):
            self.assertEqual(len(list(profile_shape.proposals(gray))), 6)

    def test_repeated_support_required_for_marginal_peak(self):
        g = np.zeros((100, 160), "u1")

        def assess(scores, width=18):
            evidence = {"edge_score": 4.1, "relative_score": 1.0}
            with patch.object(profile_shape, "align", return_value=(scores, 1.0)):
                accepted = profile_shape.aligned_support(
                    g, 65, 27, width, 0.25, np.array([0.65, 0.7]), evidence
                )
            return accepted, evidence

        passed, record = assess([4.7] * 3)
        self.assertTrue(passed)
        self.assertEqual(record["agreement"], 4.89)
        self.assertFalse(assess([4.7, 2.8, 2.8])[0])
        self.assertFalse(assess([4.7] * 3, width=10)[0])

    def test_scale_fit_translates_with_image(self):
        g = np.random.default_rng(7).integers(0, 255, (108, 160), dtype="u1")
        a, score = profile_shape.align(g, 65, 48, 15.5)
        b, moved = profile_shape.align(np.roll(g, 6, axis=1), 71, 48, 15.5)
        np.testing.assert_allclose(a, b, atol=1e-4)
        self.assertAlmostEqual(score, moved, places=3)

    def test_corrected_centers_do_not_enter_proposals(self):
        from .probe_profiles import forced, stages

        gray = np.full((90, 140), 128, "u1")
        notes = [[28, 15, 11], [105, 25, 16]]
        self.assertEqual(
            stages(gray, notes, [0, 1]), {0: "no_near_peak", 1: "no_near_peak"}
        )
        rows, estimates = forced(gray, notes)
        self.assertEqual([r[0].get("parent") for r in rows], [None, 0, None, 2])
        self.assertEqual([t["piece"] for t in estimates], [0, 2])
        self.assertFalse(list(profile_shape.propose(gray)))

    def test_symmetric_shape_comparisons(self):
        g = np.random.default_rng(12).integers(0, 255, (80, 112), dtype="u1")
        self.assertEqual(grid(g, 54, 23, 24).shape, (6, 15, 15))
        self.assertEqual(len(rules()[0]), 160)
        np.testing.assert_allclose(votes(g, 54, 23, 24), votes(g[:, ::-1], 57, 23, 24))
        for w in profile_shape.tables():
            self.assertEqual(w.shape, (13, 13, 8))
            self.assertAlmostEqual(float(np.linalg.norm(w)), 1, places=2)

    def test_abstain_without_structural_signal(self):
        x = np.broadcast_to(np.arange(160), (104, 160))
        for g in [np.zeros_like(x), x, (x % 12 < 6) * 250]:
            self.assertFalse(list(profile_shape.propose(g.astype("u1"))))

    def test_person_and_cat_conflict(self):
        def piece(name, x, y, size, parent=None):
            p = {"role": name}
            if parent is not None:
                p["parent"] = parent
            return (
                p,
                np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]]),
                "test",
            )

        rows = [
            piece("person", 10, 10, 12),
            piece("person_head", 12, 11, 5, 0),
            piece("leg", 12, 21, 5, 0),
            piece("cat", 5, 5, 40),
            piece("cat_head", 6, 6, 20, 3),
            piece("person", 70, 10, 12),
            piece("person_head", 72, 11, 5, 5),
        ]
        result = layer(rows)
        self.assertEqual(
            [p["role"] for p, _, _ in result],
            ["cat", "cat_head", "person", "person_head"],
        )
        self.assertEqual([p.get("parent") for p, _, _ in result], [None, 0, None, 2])

    def test_reorder_keeps_subtrees(self):
        rows = [
            ({"role": "person"}, [], "earlier"),
            ({"role": "person_head", "parent": 0}, [], "earlier"),
            ({"role": "person"}, [], PROFILE_RULE),
            ({"role": "person_head", "parent": 2}, [], PROFILE_RULE),
            ({"role": "leg", "parent": 2}, [], PROFILE_RULE),
        ]
        result = layer(rows)
        self.assertEqual([p.get("parent") for p, _, _ in result], [None, 0, 0, None, 3])
        self.assertEqual(result[-1][-1], "earlier")

    def test_review_does_not_double_count(self):
        q = np.array([[5, 4], [15, 16]])
        centers, boxes = match([(0, q, True), (1, q, True)], [[10, 10, 10]])
        self.assertEqual((len(centers), len(boxes)), (1, 1))

    @unittest.skipUnless(
        (ROOT / "cache/inverse_frames").exists(), "local development cache"
    )
    def test_supervision_disjoint_from_35(self):
        marks = json.loads((profile_shape.HERE / "shoulder_marks.json").read_bytes())
        groups, original = splits()
        self.assertTrue(set(map(int, marks)) <= set(groups["development"]) - original)
        self.assertEqual(sum(map(len, marks.values())), 219)

    @unittest.skipUnless((ROOT / "cache/contours/94651.jpg").exists(), "local photos")
    def test_independent_edits_from_image(self):
        lib = Library()
        for uid, role, expected in [
            (94651, "cat", 2),
            (67988, "person", 2),
            (67178, "bus", 1),
        ]:
            g = cv2.cvtColor(image(uid, uid > 87207), cv2.COLOR_RGB2GRAY)
            items = Pieces(np.array(g.shape[1::-1]) * 4)
            search(g, items)
            rows = [(part, q / 4, t["rule"]) for part, q, t in layer(items.rows)]
            z = latent(list(g.shape[1::-1]), rows, lib.version)
            roots = [i for i, (p, _, _) in enumerate(rows) if p["role"] == role]
            self.assertEqual(len(roots), expected)
            root = roots[-1]
            family = {root}
            before = lib.expand(z)
            after = lib.expand(lib.edit(z, f"piece_{root + 1}", move=[8, 4]))
            for i, (p, _, _) in enumerate(rows):
                if p.get("parent") in family:
                    family.add(i)
                name = f"environment.{i}"
                change = transform(name, after["groups"]) - transform(
                    name, before["groups"]
                )
                np.testing.assert_allclose(
                    change[:, 2], [8, 4, 0] if i in family else [0, 0, 0]
                )
            self.assertGreater(len(family), 1)
            if role == "cat":
                self.assertNotIn("eye", [rows[i][0]["role"] for i in family])
                self.assertNotIn("person", [p["role"] for p, _, _ in rows])
