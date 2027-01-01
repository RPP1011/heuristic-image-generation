"""Independent controls for shoulder evidence and family preservation."""

import unittest
from unittest.mock import patch

import numpy as np

from . import flank_shape as flank
from . import profile_shape
from .object_shapes import layer
from .room_rules import Pieces


def family(distance=None):
    pieces = Pieces(np.array([160, 120]))
    head = np.array([[40.0, 10.0], [50.0, 10.0], [50.0, 22.0], [40.0, 22.0]])
    body = np.array([[34.0, 22.0], [56.0, 22.0], [56.0, 65.0], [34.0, 65.0]])
    for offset in [0] if distance is None else [0, distance]:
        parent = len(pieces.rows)
        pieces.add("person", "fabric", body + [offset, 0], "torso")
        pieces.add("person_head", "skin", head + [offset, 0], "head", parent)
    return pieces


class FlankTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((120, 160), 128, np.uint8)

    def test_no_wraparound_or_flat_edge_signal(self):
        self.gray[:, -2:] = 255
        patch_image = flank.unit(self.gray, 1, 12, 10)
        self.assertEqual(patch_image.shape, (97, 81))
        np.testing.assert_array_equal(patch_image, 128)
        for extract in (flank.haar, flank.directional):
            np.testing.assert_array_equal(extract(patch_image), 0)
        self.assertEqual(list(flank.propose(self.gray, [], family())), [])

    def test_reflection_preserves_paired_features(self):
        patch_image = np.random.default_rng(62).uniform(0, 255, (97, 81)).astype("f")
        for extract in (flank.haar, flank.directional):
            np.testing.assert_allclose(
                extract(patch_image), extract(patch_image[:, ::-1]), atol=5e-5
            )

    def test_fit_and_inference_agree_on_width(self):
        features = flank.expand(self.gray, 80, 12, 10, np.zeros(1057))
        self.assertEqual(len(features), 8169)
        self.assertTrue(np.isfinite(flank.evaluate(features)))
        np.testing.assert_allclose(
            flank.evaluate(np.stack([features] * 2)), flank.evaluate(features)
        )
        self.assertTrue(
            np.isfinite(flank.resample(self.gray, family().rows[1][1])).all()
        )

    def test_isolated_contradiction_preserves_neighbor_and_children(self):
        with patch.object(flank, "resample", return_value=(-3.0, -3.0)):
            self.assertEqual(list(flank.rejected(self.gray, family(14))), [])
            self.assertEqual(list(flank.rejected(self.gray, family(50))), [0, 2])
        items = family(50)
        with patch.object(flank, "resample", side_effect=[(-4.0, -3.0), (-2.0, -1.0)]):
            self.assertEqual(flank.reconsider(self.gray, items, []), 1)
        self.assertEqual(len(items.rows), 2)
        self.assertEqual(items.rows[1][0]["parent"], 0)
        self.assertEqual(items.rows[1][1][:, 0].min(), 90.0)

    def test_crop_gate_and_competing_alignment(self):
        items = Pieces(np.array([160, 120]))
        weights = profile_shape.tables()[1]
        evidence = np.sign(weights)
        pose = [0.0] * 19
        pose[11:16] = [3.0, 4.0, 3.0, 0.0, 3.0]
        pose[-2] = 1
        shapes = [(p["role"], q) for p, q, _ in family().rows]

        def proposed(y):
            peaks = [(4.0, 45.0, y, 10.0, evidence)]
            return list(flank.propose(self.gray, peaks, items))

        with (
            patch.object(flank.outline_shape, "pose_at", return_value=(pose, shapes)),
            patch.object(flank, "score", return_value=(2.0, 2.0)),
        ):
            self.assertEqual(len(proposed(85)), 1)
            self.assertEqual(len(proposed(20)), 0)
            pose[15] = 3.99
            self.assertEqual(len(proposed(85)), 0)

    def test_vessel_needs_matching_scale_and_location(self):
        head = family().rows[1][1]
        anchor = np.stack([head.min(0), head.max(0)])

        def match(q, role="cup"):
            return flank.on_vessel([({"role": role}, q, {})], anchor)

        self.assertTrue(match(head))
        self.assertFalse(match(head + [10, 0]))
        self.assertFalse(match(3 * (head - head.mean(0)) + head.mean(0)))
        self.assertFalse(match(head, "wall"))

    def test_provisional_torso_behind_tableware(self):
        from .object_shapes import FLANK_RULE

        items = family()
        items.rows[0][2]["rule"] = FLANK_RULE
        items.add("bowl", "clay", items.rows[0][1], "dish")
        items.add("bowl_rim", "paper", items.rows[1][1], "lip", 2)
        items.rows[1][0]["parent"] = 2
        items.rows[3][0]["parent"] = 0
        rows = layer(items.rows[2:] + items.rows[:2])
        self.assertEqual(
            [p["role"] for p, _, _ in rows],
            ["person", "person_head", "bowl", "bowl_rim"],
        )
        self.assertEqual(rows[3][0]["parent"], 2)

    def test_furniture_behind_existing_people(self):
        items = family()
        poly = items.rows[0][1]
        for parent, part in [("bed", "pillow"), ("dining_table", None)]:
            root = len(items.rows)
            items.add(parent, "fabric", poly, "surface")
            if part:
                items.add(part, "fabric", poly, "cushion", root)
        rows = layer(items.rows)
        ids = {p["role"]: k for k, (p, _, _) in enumerate(rows)}
        for name in ["bed", "pillow", "dining_table"]:
            self.assertLess(ids[name], ids["person"])
        for role, owner in [("pillow", "bed"), ("person_head", "person")]:
            self.assertEqual(rows[ids[role]][0]["parent"], ids[owner])
