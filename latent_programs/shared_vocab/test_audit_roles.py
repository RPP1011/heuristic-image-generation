import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .audit_roles import report


class Roles(unittest.TestCase):
    def test_multiple_outputs_and_multiple_paths(self):
        scene = {
            "structure": {
                "pieces": [
                    {"role": "chair"},
                    {"role": "leg", "parent": 0},
                    {"role": "leg", "parent": 0},
                    {},
                    {"role": "chair"},
                ]
            }
        }
        row = {
            "id": 1,
            "expected": {"5": "chair", "6": "person"},
            "after": {
                "labels": ["chair", "leg"],
                "detections": [
                    {"role": "chair", "box": 5, "mask": 5},
                    {"role": "chair", "box": 6},
                ],
            },
        }
        rules = {
            "pieces": [{"rule": v} for v in ["seat", "seat", "seat", "edge", "back"]]
        }
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "errors.jsonl").write_text(json.dumps(row))
            with ZipFile(root / "automatic.zip", "w") as f:
                f.writestr("1/latent.json", json.dumps(scene))
                f.writestr("1/rules.json", json.dumps(rules))
            summary, data, outputs = report(root)
        self.assertEqual(summary["roles"], 2)
        self.assertEqual(summary["pieces"], 4)
        self.assertEqual(summary["multi_label_descriptions"], 1)
        self.assertEqual(summary["labels_with_multiple_descriptions"], 1)
        self.assertEqual(outputs["seat"], {"chair": 1, "leg": 2})
        chair, leg, person = data
        self.assertEqual(chair["joint_hits"], 1)
        self.assertEqual(leg["visible_photos"], 1)
        self.assertEqual(json.loads(leg["parents"]), {"chair": 2})
        self.assertEqual(person["position"], "unobserved")
