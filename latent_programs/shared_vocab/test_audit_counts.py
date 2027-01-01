import unittest

from .audit_counts import by_size, count_bounds


def photo(i, roles, *predictions):
    return {
        "id": i,
        "expected": {str(j): r for j, r in enumerate(roles)},
        "after": {"detections": list(predictions)},
    }


class TestAuditCounts(unittest.TestCase):
    def test_count_limits_are_per_photo_and_class(self):
        ok = {"role": "cup", "box": 0, "box_iou": 0.50, "mask": 0, "mask_iou": 0.75}
        rows = [
            photo(1, ["cup", "cup", "cup", "bottle"], ok, {"role": "cup"}),
            photo(2, ["chair"], {"role": "cup"}, {"role": "cup"}),
            photo(3, ["cup"], {"role": "chair"}),
        ]
        c = count_bounds(rows)["all"]
        self.assertEqual(
            c,
            {
                "targets": 6,
                "predicted": 5,
                "matches": 1,
                "label_count_ceiling": 2,
                "unseen_class": 1,
                "no_prediction_here": 2,
                "too_few": 1,
                "placement_or_assignment": 1,
                "excess": 3,
            },
        )

    def test_box_and_mask_must_match_the_same_instance(self):
        d = {"role": "cup", "box": 0, "box_iou": 0.8, "mask": 1, "mask_iou": 0.6}
        c = count_bounds([photo(1, ["cup", "cup"], d)])["cup"]
        self.assertEqual(c["matches"], 0)
        self.assertEqual(c["placement_or_assignment"], 1)
        self.assertEqual(c["too_few"], 1)

    def test_duplicate_or_incorrect_claim_is_invalid(self):
        d = {"role": "cup", "box": 0, "box_iou": 0.7}
        for claims in ([d, d], [dict(d, role="chair")], [dict(d, box_iou=0.49)]):
            with self.assertRaises(ValueError):
                count_bounds([photo(1, ["cup"], *claims)])

    def test_shorter_side_rescaling_and_crowd_exclusion(self):
        rows = [photo(1, ["person", "person"])]
        refs = {
            "1": {
                "size": [640, 480],
                "categories": [
                    {"id": 0, "iscrowd": 0, "bbox": [0, 0, 32, 200]},
                    {"id": 1, "iscrowd": 0, "bbox": [0, 0, 70, 28]},
                    {"id": 2, "iscrowd": 1, "bbox": [0, 0, 320, 200]},
                ],
            }
        }
        c = by_size(rows, refs)
        self.assertEqual(c["repeated", "all"]["targets"], 2)
        self.assertEqual(c["person", "8_to_under_16"]["targets"], 1)
        self.assertEqual(c["all", "under_8"]["targets"], 1)
