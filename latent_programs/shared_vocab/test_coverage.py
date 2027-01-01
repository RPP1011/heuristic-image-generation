"""Controls for the RGB measurement / evaluation boundary."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from .coverage_study import combine, latent, rate
from .label_targets import target
from .library import Library
from .object_shapes import search
from .review_parts import compare
from .room_rules import Pieces
from .test_octagon_shape import synthetic


class CoverageTest(unittest.TestCase):
    def test_individual_cannot_claim_a_review_group(self):
        box = [2, 2, 12, 14]
        trace = {"size": [16, 16], "pieces": [{"polygon": box}]}
        group, person = compare(
            [{"role": "person"}],
            trace,
            [["person", "group", box], ["person", "object", box]],
        )
        self.assertEqual(group["status"], "group_pending")
        self.assertNotIn("piece", group)
        self.assertEqual(person["status"], "matched")

    def test_direct_object_edit(self):
        lib = Library()
        z = {
            "vocabulary": lib.version,
            "instances": [],
            "structure": {
                "pieces": [
                    {
                        "form": "inset",
                        "role": "zebra",
                        "outline": [32, 80, 130, 80, 128, 128, 32, 128],
                    },
                    {
                        "form": "detail",
                        "role": "zebra_leg",
                        "outline": [50, 125, 60, 125, 55, 176, 50, 176],
                        "parent": 0,
                    },
                    {
                        "form": "oxblood",
                        "role": "stop_sign",
                        "outline": [
                            172,
                            4,
                            194,
                            4,
                            210,
                            20,
                            210,
                            44,
                            194,
                            60,
                            172,
                            60,
                            156,
                            44,
                            156,
                            20,
                        ],
                    },
                ]
            },
        }
        before = lib.describe(z)
        self.assertEqual(before["entities"][1]["parent"], "piece_1")
        edited = lib.edit(z, "zebra", move=[8, 4])
        self.assertEqual(edited["structure"]["pieces"][0]["shift"], [8, 4])
        self.assertEqual(edited["structure"]["pieces"][2], z["structure"]["pieces"][2])
        self.assertEqual(lib.resolve(z, "stop sign")["id"], "piece_3")

    def test_no_reference_needed_for_detection(self):
        items = Pieces(np.array([640, 512]))
        with patch("shared_vocab.label_targets.references", side_effect=AssertionError):
            counts = search(synthetic(), items)
        self.assertEqual(counts["stop_sign"], 1)
        self.assertEqual(items.rows[0][0]["role"], "stop_sign")
        self.assertTrue(items.rows[0][2]["uncertain"])
        self.assertNotIn("fit", items.rows[0][0])

    def test_keep_families(self):
        def row(role, parent=None):
            part = {"role": role, "form": "slab"}
            if parent is not None:
                part["parent"] = parent
            return [part, [[2, 3], [7, 4], [6, 9], [3, 11]], "shape"]

        record = {
            "before": [row("chair")],
            "tested": [
                row("clock"),
                row("toilet"),
                row("toilet_lid", 1),
                row("zebra"),
                row("zebra_leg", 3),
            ],
        }
        current = combine(record, "after")
        self.assertEqual(
            [r[0]["role"] for r in current], ["chair", "zebra", "zebra_leg"]
        )
        self.assertEqual(current[-1][0]["parent"], 1)
        self.assertEqual(combine(record, "all_candidates")[-1][0]["parent"], 4)
        self.assertEqual(record["tested"][-1][0]["parent"], 3)
        self.assertEqual(
            latent([160, 120], current, "a")["structure"]["pieces"][-1]["parent"], 1
        )

    def test_duplicate_claims_and_crowds(self):
        poly = [10, 10, 40, 10, 40, 40, 10, 40]
        obj = {
            "id": 5,
            "category_id": 24,
            "bbox": [10, 10, 30, 30],
            "segmentation": [poly],
            "iscrowd": 0,
            "area": 900,
        }
        ref = {
            "size": [160, 120],
            "categories": [obj, {**obj, "id": 6, "iscrowd": 1, "segmentation": {}}],
        }
        row = [{"role": "zebra", "form": "slab"}, np.array(poly).reshape(-1, 2), "test"]
        rated = rate([row, row], ref["size"], ref, {"zebra": 24})
        for kind in ("box", "mask"):
            self.assertEqual([d.get(kind) for d in rated["detections"]], [None, 5])
        corrected = target(
            1,
            ref,
            {24: "zebra"},
            [["zebra_leg", "slab", [10, 38, 20, 50], "zebra"]],
            "v",
        )
        self.assertEqual(corrected["links"][1]["shape"], "crowd_extent")
        self.assertIn("parent", corrected["latent"]["structure"]["pieces"][-1])
        self.assertNotIn("segmentation", json.dumps(corrected["latent"]))
        self.assertNotIn("source", json.dumps(corrected["latent"]))

    def test_invalid_review(self):
        with self.assertRaises(ValueError):
            target(
                1,
                {"size": [80, 40], "categories": []},
                {},
                [["zebra_leg", "slab", [1, 1, 30, 22], "zebra"]],
                "v",
            )

    def test_background_layer_preserves_parentage(self):
        from .object_shapes import layer

        parts = [
            ({"role": "zebra"}, None, None),
            ({"role": "zebra_leg", "parent": 0}, None, None),
            ({"role": "horizontal_slats"}, None, None),
            ({"role": "sky"}, None, None),
        ]
        ordered = layer(parts)
        self.assertEqual(
            [p["role"] for p, _, _ in ordered],
            ["sky", "horizontal_slats", "zebra", "zebra_leg"],
        )
        self.assertEqual(ordered[-1][0]["parent"], 2)
        self.assertEqual(parts[1][0]["parent"], 0)

    def test_corrected_overlap_is_separate_from_identification(self):
        from .replay_labels import corrected

        poly = [10, 10, 50, 10, 50, 50, 10, 50]
        obj = {
            "id": 11,
            "category_id": 24,
            "bbox": [10, 10, 40, 40],
            "segmentation": [poly],
            "iscrowd": 0,
            "area": 1600,
        }
        ref = {
            "size": [160, 120],
            "categories": [obj, {**obj, "id": 12, "category_id": 1}],
        }
        labels = {24: "zebra", 1: "person"}
        z = target(1, ref, labels, [], "v")
        a, b = corrected(z["latent"], z["links"], ref["size"], ref, labels)
        self.assertTrue(a["alone_mask"] and b["alone_mask"])
        self.assertFalse(a["visible_mask"])
        self.assertTrue(b["visible_mask"])
        single = target(
            1,
            {**ref, "categories": [obj]},
            labels,
            [["zebra_leg", "slab", [10, 10, 50, 50], "zebra"]],
            "v",
        )
        (c,) = corrected(
            single["latent"],
            single["links"],
            ref["size"],
            {**ref, "categories": [obj]},
            labels,
        )
        self.assertTrue(c["visible_mask"])

    def test_queue_keeps_false_alarms_and_rounding(self):
        from .review_queue import failures, priority

        record = {
            "id": 12,
            "expected": {"4": "person", "5": "clock", "6": "book", "7": "person"},
            "after": {
                "labels": ["person"],
                "detections": [
                    {"piece": 3, "role": "person", "mask": 4, "box": 4},
                    {"piece": 8, "role": "zebra"},
                ],
            },
            "all_candidates": {"detections": [{"role": "clock"}]},
            "missed_box": [5, 6, 7],
            "missed_mask": [5, 6, 7],
        }
        replay = {
            "automatic_quantized": [{"piece": 3, "role": "person", "box": 4}],
            "corrected_failures": [],
        }
        r = failures(record, replay, [], [112], True)
        self.assertEqual(r["unverified_pieces"], [8])
        self.assertEqual(r["crowds"], [112])
        self.assertEqual(
            [r["unresolved"][i]["stage"] for i in range(4, 8)],
            ["rounding", "experimental_only", "no_proposal", "localization_or_count"],
        )
        self.assertLess(priority({**r, "blank": True}), priority(r))

    def test_group_evidence_is_not_an_individual_match(self):
        from .crowd_review import decode, inspect_group
        from .generalize_study import measurements

        ann = {"id": 7, "segmentation": {"size": [4, 6], "counts": [8, 4, 12]}}
        truth = decode(ann["segmentation"])
        self.assertTrue(truth[:, 2].all())
        self.assertEqual(int(truth.sum()), 4)
        with self.assertRaises(ValueError):
            decode({"size": [4, 6], "counts": [8, 4, 11]})
        empty = measurements([4, 6], [])
        group = inspect_group(ann, [6, 4], "person", empty, [])
        self.assertEqual(group["covered_fraction"], 0)
        self.assertEqual(group["status"], "unresolved")
