"""Synthetic phrase grammar tests. The labels are intentionally arbitrary."""

import json
import unittest

from regions.language import parse


class LanguageTests(unittest.TestCase):
    def test_compound_preserves_label(self):
        labels = ["Crane", "Paper Crane", "arch"]
        result = parse("Two violet paper-cranes hover over an ochre arch.", labels)
        self.assertEqual(
            json.loads(json.dumps(result)),
            {
                "objects": [
                    {"label": "Paper Crane", "count": 2, "color": "violet"},
                    {"label": "arch", "count": 1, "color": "ochre"},
                ],
                "relation": "above",
            },
        )
        self.assertEqual(
            result,
            parse("Two violet paper-cranes hover over an ochre arch.", labels[::-1]),
        )

    def test_attachments(self):
        objects = parse(
            "A pair of red urns beneath three yellow kites and a gong painted grey",
            ["gong", "urn", "kite"],
        )["objects"]
        self.assertEqual([o["count"] for o in objects], [2, 3, 1])
        self.assertEqual([o["color"] for o in objects], ["red", "yellow", "gray"])

    def test_irregular_and_regular(self):
        labels = ["goose", "oak leaf", "arch", "firefly", "wolf"]
        text = (
            "Six geese, seven oak leaves, 3 arches, twenty-one fireflies and two wolves"
        )
        objects = parse(text, labels)["objects"]
        self.assertEqual([o["label"] for o in objects], labels)
        self.assertEqual([o["count"] for o in objects], [6, 7, 3, 21, 2])

    def test_spatial_order(self):
        for text, expected in [
            ("a lute right above a plinth", "above"),
            ("a lute on the right of the plinth", "right"),
            ("a lute west of a plinth", "left"),
            ("the lute underneath the plinth", "below"),
            ("the lute beside the plinth", None),
            ("below the lute stands the plinth", "above"),
            ("on the left, a lute, on the right, a plinth", "left"),
            ("a lute and a plinth on its left", "right"),
            ("to the left of the lute sits the plinth", "right"),
        ]:
            with self.subTest(text=text):
                result = parse(text, ["plinth", "lute"])
                self.assertEqual(result["relation"], expected)
                self.assertEqual(
                    [o["label"] for o in result["objects"]], ["lute", "plinth"]
                )

    def test_aliases_and_unknowns(self):
        self.assertEqual(
            parse("two blue dirigibles", ["airship"])["objects"],
            [{"label": "airship", "count": 2, "color": "blue"}],
        )
        self.assertEqual(
            parse("a dirigible", ["dirigible", "airship"])["objects"][0]["label"],
            "dirigible",
        )
        self.assertEqual(
            parse("an invisible lute", ["flute"]), {"objects": [], "relation": None}
        )
        self.assertEqual(parse("above", []), {"objects": [], "relation": None})

    def test_noun_color_disambiguation(self):
        result = parse("a peach lantern and a peach", ["peach", "lantern"])
        self.assertEqual([o["label"] for o in result["objects"]], ["lantern", "peach"])
        self.assertEqual([o["color"] for o in result["objects"]], ["peach", None])

    def test_predicates_do_not_absorb_later_modifiers(self):
        labels = ["flute", "gong"]
        objects = parse("The flute is next to two red gongs", labels)["objects"]
        self.assertEqual([o["color"] for o in objects], [None, "red"])
        objects = parse(
            "The flute is painted light blue and the gong is black", labels
        )["objects"]
        self.assertEqual([o["color"] for o in objects], ["blue", "black"])
