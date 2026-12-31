"""Synthetic command tests. The parser never needs a photo."""

import unittest

from photoedit.language import parse

_CLASSES = ["bus", "car", "traffic light", "orange", "sports ball", "TV"]


class LanguageTests(unittest.TestCase):
    def test_supported_commands(self):
        for text, source, noun, target in [
            ("Turn the red bus blue.", "red", "bus", "blue"),
            ("Change the color of the yellow car to purple", "yellow", "car", "purple"),
            ("Make the blue traffic light orange", "blue", "traffic light", "orange"),
            ("Please recolour the TV from pink to navy!", "pink", "TV", "navy"),
            (" PAINT  an orange  sports ball  CYAN ", "orange", "sports ball", "cyan"),
            ("Recolor the green orange to black.", "green", "orange", "black"),
            ("Change the purple bus to grey", "purple", "bus", "grey"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(
                    parse(text, _CLASSES),
                    {"source": source, "noun": noun, "target": target},
                )

    def test_reject_unsupported_or_ambiguous(self):
        for text in [
            "Do not turn the red bus blue.",
            "Don't change the color of the red bus to blue.",
            "Make the red bus not blue",
            "Turn the red bus blue, not green.",
            "Turn the red bus and car blue",
            "Make the blue bus by the car yellow",
            "Turn the red bus blue. Make the blue car green.",
            "Turn the red bus blue or green",
            "Make the red and yellow bus blue.",
            "Make the bus blue",
            "Make the red buses blue",
            "Make the black bus blue",
            "Make the red car invisible",
            "Make the red train blue",
            "Make the red car red",
            "",
            None,
        ]:
            with self.subTest(text=text):
                self.assertIsNone(parse(text, _CLASSES))
        self.assertIsNone(parse("Make the red bus blue", ["Bus", "bus"]))
        self.assertIsNone(parse("Make the red bus blue", []))


if __name__ == "__main__":
    unittest.main()
