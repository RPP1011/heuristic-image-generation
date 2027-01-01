"""Individual and group detections have separate geometries and denominators."""

import unittest

import numpy as np

from .audit_collections import evaluate, match, reference
from .coverage_study import latent, rate
from .review_parts import compare


class CollectionTest(unittest.TestCase):
    def setUp(self):
        self.poly = np.array([[4, 4], [11, 4], [11, 11], [4, 11]])
        self.row = ({"role": "book_group", "form": "paper"}, self.poly, "test")
        self.size = [16, 16]
        self.trace = {
            "size": self.size,
            "pieces": [{"polygon": self.poly, "rule": "test"}],
        }
        self.scene = latent(self.size, [self.row], "test")
        self.ann = {
            "id": 7,
            "category_id": 84,
            "iscrowd": 1,
            "segmentation": {"counts": [68, 8] + [8, 8] * 7 + [68], "size": self.size},
        }

    def test_single_claim_and_round_trip(self):
        groups = [self.ann, {**self.ann, "id": 8}]
        r = evaluate(self.scene, self.trace, groups, {84: "book"})["book"]
        for mode in ("measured", "replayed"):
            self.assertEqual(len(r[mode]), 1)
            self.assertEqual(r[mode][0]["mask_iou"], 1)
            self.assertEqual(r[mode][0]["box_iou"], 1)
        self.assertEqual(len(r["targets"]), 2)
        self.assertEqual(
            rate([self.row], self.size, {"categories": groups}, {"book": 84})[
                "detections"
            ],
            [],
        )
        m = reference(self.ann, self.size)
        scored = match([(0, m["mask"] > 0), (1, m["mask"] > 0)], [m])
        self.assertEqual(sum("mask" in q for q in scored), 1)

    def test_outside_crowd_and_other_class(self):
        r = evaluate(self.scene, self.trace, [], {})["book"]
        self.assertEqual(len(r["measured"]), 1)
        self.assertEqual(r["targets"], [])
        self.assertNotIn("mask", r["measured"][0])
        r = evaluate(self.scene, self.trace, [self.ann], {84: "person"})
        self.assertEqual(r["person"]["measured"], [])
        self.assertNotIn("box", r["book"]["measured"][0])

    def test_supplement(self):
        notes = [["book", kind, self.poly] for kind in ["group", "group", "object"]]
        results = compare([self.row[0]], self.trace, notes)
        self.assertEqual(
            sorted(r["status"] for r in results),
            ["matched", "missing_role", "unmatched"],
        )
