"""Synthetic captions covering local relation extraction."""

import unittest

from regions.language import _mentions, _tokens
from relations.phrases import Reader


class ReaderTests(unittest.TestCase):
    labels = ("cat", "dog", "orange", "cell phone", "bird", "mouse", "bus")

    def setUp(self):
        self.reader = Reader(self.labels)

    def test_mentions_match_reference(self):
        for text in [
            "Orange cats with oranges next to mobile phones.",
            "A mouse, two mice, and an orange cell-phone behind buses.",
            "An orange. Cats and dogs? A cat's orange bird!",
            "A cat over another cat",
            "No matching labels",
            "",
        ]:
            objects, _ = self.reader.read(text)
            self.assertEqual(
                objects, [m[2] for m in _mentions(_tokens(text), self.labels)]
            )

    def test_chain(self):
        objects, edges = self.reader.read(
            "A tiny cat is looking at two black and white dogs next to a yellow bus."
        )
        self.assertEqual(objects, ["cat", "dog", "bus"])
        self.assertEqual(
            edges,
            [
                {"i": 0, "j": 1, "bridge": "looking at", "hard": None},
                {"i": 1, "j": 2, "bridge": "next to", "hard": "beside"},
            ],
        )

    def test_breaks(self):
        _, edges = self.reader.read("A cat. A dog beside a bus; a mouse under a bird.")
        self.assertEqual(
            [(e["i"], e["j"], e["hard"]) for e in edges],
            [(1, 2, "beside"), (3, 4, "below")],
        )

    def test_directions(self):
        for text, expected in [
            ("A cat is right above the dog", "above"),
            ("A cat is on top of the dog", "above"),
            ("A cat is to the left of the dog", "left"),
            ("To the left of the cat sits a dog", "right"),
            ("Below a cat is a dog", "above"),
            ("On the left, a cat, on the right a dog", "left"),
            ("A cat and a dog on its right", "left"),
            ("A cat and to its left a dog", "right"),
            ("A cat right next to a dog", "beside"),
            ("A cat beside a dog", "beside"),
            ("A cat in front of a dog", None),
            ("A cat and a dog running over grass", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.reader.read(text)[1][0]["hard"], expected)

    def test_no_signal(self):
        for text in [
            "cat, dog",
            "a red cat and a blue dog",
            "cat isn't above dog",
            "cat not left of dog",
            "cat or dog",
            "cat without a dog",
        ]:
            self.assertEqual(
                self.reader.read(text)[1],
                [{"i": 0, "j": 1, "bridge": "", "hard": None}],
            )
