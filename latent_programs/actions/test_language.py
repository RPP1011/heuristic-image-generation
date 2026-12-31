"""Action grammar checks with small, caller-defined vocabularies."""

import unittest

from actions.language import parse


class ActionGrammarTests(unittest.TestCase):
    def test_voice_and_color(self):
        labels = ["Fox", "paper crane", "crane"]
        expected = {
            "actor": "Fox",
            "verb": "Carry",
            "object": "paper crane",
            "actor_color": "red",
            "object_color": "gray",
        }
        for text in [
            "A red fox carries a grey paper crane.",
            "A red fox carrying a gray paper-crane",
            "A gray paper crane was carried by the red fox.",
            "The grey paper crane being carried by a red fox",
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse(text, labels, ["Carry"]), expected)

    def test_forms(self):
        cases = {
            "hold": "held",
            "ride": "rode",
            "sit": "sitting on",
            "cut": "cutting",
            "kick": "kicked",
            "throw": "threw",
            "catch": "catches",
            "hit": "hitting",
            "look": "looks at",
            "lay": "lying on",
            "drink": "drank from",
            "read": "reads",
            "eat": "ate",
            "jump": "jumps over",
            "pick_up": "picked up",
        }
        for verb, phrase in cases.items():
            with self.subTest(phrase=phrase):
                result = parse(f"A robot {phrase} a cube", ["cube", "robot"], cases)
                self.assertEqual(result["verb"], verb)
                self.assertEqual((result["actor"], result["object"]), ("robot", "cube"))

    def test_alias_precedence(self):
        self.assertEqual(
            parse("A child in green rode a bike", ["person", "bicycle"], ["ride"]),
            {
                "actor": "person",
                "verb": "ride",
                "object": "bicycle",
                "actor_color": "green",
                "object_color": None,
            },
        )
        self.assertEqual(
            parse("A child rode a bike", ["child", "person", "bike"], ["ride"])[
                "actor"
            ],
            "child",
        )

    def test_compound_actions(self):
        verbs = ["talk_on_phone", "work_on_computer"]
        labels = ["person", "cell phone", "laptop"]
        result = parse("A man talking on his blue phone", labels, verbs)
        self.assertEqual(
            (result["verb"], result["object"], result["object_color"]),
            ("talk_on_phone", "cell phone", "blue"),
        )
        self.assertEqual(
            parse("A woman works on a laptop", labels, verbs)["verb"],
            "work_on_computer",
        )
        self.assertIsNone(parse("A man talking on a laptop", labels, verbs))

    def test_equipment(self):
        for word, verb, obj in [
            ("skis", "ski", "skis"),
            ("surfed", "surf", "surfboard"),
            ("skateboarding", "skateboarding", "skateboard"),
            ("snowboarding", "snowboard", "snowboard"),
        ]:
            with self.subTest(word=word):
                self.assertEqual(
                    parse(f"A child {word}", ["person", obj], [verb])["object"], obj
                )
        self.assertEqual(
            parse("A girl skiing on red skis", ["person", "skis"], ["ski"])[
                "object_color"
            ],
            "red",
        )

    def test_unsupported(self):
        for text in [
            "A fox",
            "holding a kite",
            "a fox holding",
            "a fox holds two kites",
            "a fox holds a kite and a drum",
            "a fox isn't holding the kite",
            "a fox near a kite",
            "a fox on a skateboard",
            "a fox carries a kite",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(
                    parse(
                        text,
                        ["fox", "kite", "drum", "skateboard"],
                        ["hold", "skateboard"],
                    )
                )
