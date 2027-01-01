"""Same-instance accuracy from independently assigned box and mask matches."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .accuracy import report


class AccuracyTest(unittest.TestCase):
    def test_crossed_assignments_surplus_and_no_targets(self):
        first = {"role": "bowl", "box": 1, "mask": 1}
        second = {"role": "bowl", "box": 2, "mask": 2}
        correct = [first, second]
        crossed = [dict(first, mask=2), dict(second, mask=1)]
        extra = correct + [{"role": "bowl"}]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            records, replay = [], []
            for uid, predictions in enumerate((correct, crossed, extra, [])):
                result = {
                    "labels": ["bowl"] if predictions else [],
                    "detections": predictions,
                }
                records.append(
                    {
                        "id": uid,
                        "expected": {"1": "bowl", "2": "bowl"} if predictions else {},
                        "after": result,
                        "all_candidates": result,
                    }
                )
                replay.append(
                    {"id": uid, "automatic_quantized": correct if predictions else []}
                )
            for name, rows in (("errors", records), ("replay_errors", replay)):
                (root / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
            stats = report(root)
        self.assertEqual(stats["photos_with_object_proposal"], 3)
        self.assertEqual(stats["box"]["hits"], 6)
        self.assertEqual(stats["mask"]["hits"], 6)
        joint = stats["box_and_mask"]
        self.assertEqual(joint["hits"], 4)
        self.assertEqual(joint["integer_replay_hits"], 6)
        self.assertEqual(joint["photos_with_all_hits"], 2)
        self.assertEqual(joint["photos_with_all_hits_and_no_extra_predictions"], 1)
        bowl = stats["by_class"]["bowl"]
        self.assertEqual(bowl["predictions"], 7)
        self.assertEqual(bowl["box_and_mask"]["precision"], 4 / 7)
        self.assertEqual(bowl["box_and_mask"]["recall"], 4 / 6)

    def test_missing_category_and_unmatched_proposal(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            records, replay = [], []
            for uid, role in enumerate((None, "car")):
                result = {
                    "labels": [role] if role else [],
                    "detections": [{"role": role}] if role else [],
                }
                records.append(
                    {
                        "id": uid,
                        "expected": {"9": "chair"},
                        "after": result,
                        "all_candidates": result,
                    }
                )
                replay.append({"id": uid, "automatic_quantized": result["detections"]})
            for name, rows in (("errors", records), ("replay_errors", replay)):
                (root / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
            classes = report(root)["by_class"]
        self.assertEqual(classes["chair"]["in_unnamed_photos"], 1)
        self.assertEqual(classes["chair"]["box_and_mask"]["recall"], 0)
        self.assertIsNone(classes["chair"]["box_and_mask"]["precision"])
        self.assertEqual(classes["car"]["box_and_mask"]["precision"], 0)
        self.assertIsNone(classes["car"]["box_and_mask"]["recall"])
