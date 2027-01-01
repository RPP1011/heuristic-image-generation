"""Test primitive invariants, tree paths, repeated detections and merge guards."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import branch_detector as bd
from . import (
    branch_probe,
    region_profiles,
    scene_checks,
    span_profile,
)


class Measurements(unittest.TestCase):
    def test_surround(self):
        g = np.zeros((48, 64), "u1")
        cv.rectangle(g, (16, 10), (40, 36), 189, -1)
        q = [[13, 7, 44, 40]]
        a = region_profiles.profiles(g, q)
        cv.line(g, (42, 18), (62, 18), 210, 2)
        b = region_profiles.profiles(g, q)
        self.assertGreater(b["energy_escape"][0], a["energy_escape"][0])
        self.assertEqual(len(b), 32)
        self.assertTrue(all(np.isfinite(s).all() for s in b.values()))
        with self.assertRaises(ValueError):
            region_profiles.profiles(g, [[-1, 3, 17, 36]])

    def test_same_role_can_have_two_sites(self):
        q = np.array([[1, 2, 19, 25], [2, 2, 19, 24], [46, 2, 64, 25]])
        self.assertEqual(bd.select(q, np.array([0.7, 0.8, 0.6])), [1, 2])
        self.assertEqual(bd.select(q, np.array([0.7, 0.8, 0.6]), minimum=0.75), [1])

    def test_paths_agree_with_parallel_votes(self):
        g = np.random.default_rng(71).integers(0, 256, (90, 110), dtype="u1")
        q, x = bd.regions(g)
        self.assertGreater(len(q), 3)
        self.assertEqual(x.shape, (len(q), 76))
        for role in bd.programs()["roles"]:
            first = bd.score(role, x[:3])
            for j, row in enumerate(x[:3]):
                paths = bd.explain(role, row)
                self.assertEqual(len(paths), 24)
                self.assertAlmostEqual(
                    float(first[j]), np.mean([p["vote"] for p in paths]), places=6
                )
                for path in paths:
                    self.assertLessEqual(len(path["tests"]), 10)
                    self.assertTrue(
                        all(
                            (value <= cut) == (op == "<=")
                            for n, value, op, cut in path["tests"]
                        )
                    )

    def test_no_scores_in_scene(self):
        g = np.random.default_rng(12).integers(0, 255, (90, 100), dtype="u1")
        z, e = branch_probe.encode(g, "demo", roles=["person", "person", "handbag"])
        self.assertEqual(e["unsupported"], ["handbag"])
        self.assertGreater(len(e["offers"]), 1)
        for piece in z["structure"]["pieces"]:
            self.assertEqual(set(piece), {"role", "form", "outline"})
        with self.assertRaises(ValueError):
            branch_probe.encode(g, "demo", limit=0)
        with self.assertRaises(ValueError):
            branch_probe.encode(g, "demo", roles=["unknown-role"])
        self.assertFalse(branch_probe.encode(g, "demo", roles=["handbag"])[1]["offers"])
        self.assertFalse(branch_probe.encode(g[:4, :4], "demo")[1]["offers"])

    def test_training_support_in_both_banks(self):
        roles = bd.programs()["roles"]
        self.assertEqual(
            sum(bool(branch_probe.metadata()[n]["object_class"]) for n in roles), 39
        )
        self.assertEqual(len(roles), 83)
        self.assertIn("cup_rim", roles)
        self.assertIn("person_head", roles)
        self.assertIn("airplane", roles)
        self.assertTrue(all(branch_probe.metadata()[n]["form"] for n in roles))

    def test_optional_frequency_weighting(self):
        g = np.random.default_rng(223).integers(0, 256, (90, 110), dtype="u1")
        bank = branch_probe.metadata()
        self.assertEqual(len(bank), 215)
        self.assertEqual(
            set(bd.programs()["roles"]),
            {n for n, b in bank.items() if b["positive_photos"] >= 3},
        )
        _, report = branch_probe.encode(
            g, "demo", roles=["person", "airplane", "cargo_rack"], balance=0.25
        )
        self.assertEqual(report["unsupported"], ["cargo_rack"])
        values = [
            e["mean_vote"] / bank[e["role"]]["positive_windows"] ** 0.25
            for e in report["offers"]
        ]
        self.assertTrue(values)
        self.assertEqual(values, sorted(values))
        self.assertEqual(values, [e["ranking_score"] for e in report["offers"]])
        with self.assertRaises(ValueError):
            branch_probe.encode(g, "demo", balance=-1)

    def test_tether(self):
        q = np.array([[0, 10], [16, 6], [24, 0], [32, 6], [50, 10], [25, 13]], "f")
        g = np.zeros((72, 70), "u1")
        with patch("shared_vocab.proposal_outline.trace", return_value=q):
            a = span_profile.confirm(g, [5, 8, 55, 28], {"horizontal_fraction": 0.65})
            self.assertIsNotNone(a)
            cv.line(g, (30, 28), (30, 67), 220, 2)
            self.assertIsNone(
                span_profile.confirm(g, [5, 8, 55, 28], {"horizontal_fraction": 0.65})
            )

    def test_partial_bikes_and_duplicate_donuts(self):
        size = np.array([100, 60])
        g = np.zeros((60, 100), "u1")
        q = np.array([[5, 10], [25, 10], [25, 20], [5, 20]])
        rows = [({"form": "clay", "role": "donut"}, q, "prior")]
        rings = [(0.8, [("donut", (q + 20) / size)], "test", {})]
        cycles = [(0.9, [("bicycle", q / size)], "test", {"paired_rails": False})]
        self.assertIs(
            scene_checks.verify_regions(rows, size, g, g, [], cycles, rings), rows
        )
