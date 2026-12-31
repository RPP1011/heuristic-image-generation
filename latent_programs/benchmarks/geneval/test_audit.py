"""Run with python -m unittest discover -s benchmarks/geneval."""

import json
import unittest

from check_results import audit


class Completeness(unittest.TestCase):
    def setUp(self):
        item = {"tag": "single_object", "prompt": "example"}
        self.lines = [json.dumps(item)]
        self.rows = [
            json.dumps(
                {
                    **item,
                    "filename": f"run/00000/samples/{i:04}.png",
                    "correct": i == 2,
                    "metadata": self.lines[0],
                }
            )
            for i in range(4)
        ]

    def test_score(self):
        self.assertEqual(audit(self.lines, self.rows)["macro"], 0.25)

    def test_missing(self):
        self.assertRaises(ValueError, audit, self.lines, self.rows[:-1])

    def test_duplicate(self):
        self.assertRaises(ValueError, audit, self.lines, self.rows + [self.rows[2]])

    def test_unrelated(self):
        self.assertRaises(
            ValueError,
            audit,
            self.lines,
            [s.replace("example", "another") for s in self.rows],
        )
