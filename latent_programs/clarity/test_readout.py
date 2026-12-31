"""Synthetic matching tests. No detector packages or scene data needed."""

import json
import unittest

from clarity.readout import score


def _record(*targets):
    return {
        "id": 7,
        "variant": "test",
        "targets": [{"label": label, "box": box} for label, box in targets],
    }


class ReadoutTests(unittest.TestCase):
    def test_boundary_threshold_and_class_filter(self):
        target = _record(("orb", [10, 10, 20, 20]))
        accepted = ["orb", 0.5, [0, 5, 20, 35]]
        result = score(
            target,
            [
                accepted,
                ["orb", 0.499, [11, 11, 12, 12]],
                ["arch", 0.9, [12, 12, 16, 16]],
            ],
        )
        self.assertEqual(
            json.loads(json.dumps(result)),
            {
                "id": 7,
                "variant": "test",
                "hits": [True],
                "exact": True,
                "detections": [accepted],
            },
        )

    def test_single_detection_cannot_count_twice(self):
        target = ("orb", [0, 0, 10, 10])
        result = score(_record(target, target), [["orb", 0.75, [1, 1, 3, 3]]])
        self.assertEqual(result["hits"], [True, False])
        self.assertFalse(result["exact"])

    def test_overlapping_targets_need_reassignment(self):
        record = _record(("orb", [0, 0, 14, 10]), ("orb", [0, 0, 5, 10]))
        detections = [["orb", 0.95, [1, 1, 3, 3]], ["orb", 0.7, [8, 2, 12, 6]]]
        for order in (detections, detections[::-1]):
            result = score(record, order)
            self.assertEqual(result["hits"], [True, True])
            self.assertTrue(result["exact"])

    def test_correct_matches_but_extra_outside(self):
        record = _record(("orb", [0, 0, 10, 10]), ("arch", [10, 0, 20, 10]))
        result = score(
            record,
            [
                ["arch", 0.8, [11, 2, 13, 4]],
                ["orb", 0.82, [1, 1, 5, 6]],
                ["orb", 0.6, [42, 42, 52, 52]],
            ],
        )
        self.assertEqual(result["hits"], [True, True])
        self.assertFalse(result["exact"])

    def test_wrong_class_or_location(self):
        record = _record(("orb", [0, 0, 10, 10]), ("arch", [10, 0, 20, 10]))
        for detections in (
            [],
            [["arch", 0.8, [1, 1, 5, 6]], ["orb", 0.9, [6, 2, 18, 4]]],
        ):
            result = score(record, detections)
            self.assertEqual(result["hits"], [False, False])
            self.assertFalse(result["exact"])
