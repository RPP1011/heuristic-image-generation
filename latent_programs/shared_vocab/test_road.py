"""Test what survives occlusion, repeated proposals and editable parent links."""

import unittest

import numpy as np

from . import distant_shape
from . import pedestrian_shape as pedestrian
from .audit_road import check_parts
from .object_shapes import PEDESTRIAN_RULE, layer
from .room_rules import Pieces
from .traffic_votes import scan


def post(end=100):
    frame = np.full((150, 160), 220, "u1")
    frame[21:31, 75:85] = 20
    frame[31:end, 70:90] = 20
    return frame


class RoadTest(unittest.TestCase):
    def test_location_before_verification(self):
        gray = post()
        self.assertEqual(pedestrian.weights().shape, (13, 7, 8))
        x, y = scan(gray, {"person": pedestrian.weights()}, limit=1)["person"][0][1:3]
        self.assertAlmostEqual(x, 80, delta=4)
        self.assertAlmostEqual(y, 100, delta=6)
        for image in (np.zeros((160, 110), "u1"), np.zeros((12, 12), "u1"), gray):
            self.assertFalse(list(pedestrian.propose(image)))

    def test_reject_column_continuing_below_feet(self):
        for invert in (True, False):
            with self.subTest(invert=invert):
                short, tall = (255 - g if invert else g for g in (post(), post(150)))
                for image in (short, tall):
                    self.assertGreater(pedestrian.flanks(image, 80, 26, 10), 1)
                self.assertIsNotNone(pedestrian.separation(short, 80, 26, 10))
                self.assertIsNone(pedestrian.separation(tall, 80, 26, 10))
                self.assertIsNone(pedestrian.outline(tall, 80, 26, 10))

    def test_duplicate_checks_keep_independent_siblings(self):
        items = Pieces(np.array([640, 600]))
        parts = pedestrian.outline(post(), 80, 26, 10)
        other = [(role, q + [0.23, 0]) for role, q in parts]
        candidates = [
            (7.5, parts, {"standing_vote": 5.8}),
            (7, other, {"standing_vote": 5.3}),
        ]
        self.assertEqual(
            distant_shape.append(items, candidates, rule=PEDESTRIAN_RULE), 2
        )
        self.assertEqual(distant_shape.append(items, candidates), 0)
        self.assertEqual(
            [p.get("parent") for p, _, _ in items.rows], [None, 0, 0, 0, None, 4, 4, 4]
        )
        for p, _, trace in items.rows:
            self.assertEqual(trace["rule"], PEDESTRIAN_RULE)
            if p["role"] == "person":
                self.assertIn("standing_vote", trace)

    def test_layers_keep_screen_ownership(self):
        square = np.array([[0, 0], [5, 0], [5, 5], [0, 5]])
        roles = [
            {"role": "laptop"},
            {"role": "display", "parent": 0},
            {"role": "tv"},
            {"role": "display", "parent": 2},
        ]
        rows = layer([(p, square, "test") for p in roles])
        self.assertEqual(
            [p["role"] for p, _, _ in rows], ["tv", "display", "laptop", "display"]
        )
        self.assertEqual([p.get("parent") for p, _, _ in rows], [None, 0, None, 2])
        notes = [["display", "tv", [0, 0, 5, 5]]] * 2
        counts, _ = check_parts(rows, notes, ("display", "tv"))
        self.assertEqual(counts, {"reviewed": 2, "predicted": 1, "hits": 1})
        counts, _ = check_parts(rows, notes, ("display", "laptop"))
        self.assertEqual(counts, {"reviewed": 0, "predicted": 1, "hits": 0})

    def test_keep_unrelated_panels_and_restore_when_device_rejected(self):
        square = np.array([[0, 0], [40, 0], [40, 40], [0, 40]])
        rows = [
            ({"form": "panel"}, square + 2, "duplicate"),
            ({"form": "panel"}, square * 3, "wall"),
            ({"form": "panel"}, square + [42, 0], "neighbor"),
            ({"role": "tv"}, square, "tv"),
            ({"role": "display", "parent": 3}, square * 0.9 + 2, "display"),
        ]
        selected = layer(rows)
        self.assertEqual(
            [r for _, _, r in selected], ["tv", "display", "wall", "neighbor"]
        )
        self.assertEqual(selected[1][0]["parent"], 0)
        self.assertEqual(
            [r for _, _, r in layer(rows, rejected=[3])],
            ["duplicate", "wall", "neighbor"],
        )
