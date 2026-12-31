"""Synthetic protocol checks. No released prompts, model inference or VQA."""

import unittest

from PIL import Image

from benchmarks.dpg.audit import audit, gated, graph, missing
from benchmarks.dpg.prepare import grid


class ProtocolTests(unittest.TestCase):
    def test_grid(self):
        seen = []

        class Stub:
            def generate(self, text, seed):
                seen.append((text, seed))
                return Image.new("RGB", (5, 5), (seed, 0, 0)), {"seed": seed}

        image, log = grid(Stub(), "test input", 5)
        self.assertEqual(seen, [("test input", n) for n in (42, 43, 44, 45)])
        self.assertEqual(
            [image.getpixel((i, j))[0] for j in (0, 5) for i in (0, 5)],
            [42, 43, 44, 45],
        )
        self.assertEqual([v["seed"] for v in log], [42, 43, 44, 45])

    def test_skip(self):
        rows = [
            {
                "item_id": "s",
                "proposition_id": str(i),
                "dependency": str(i - 1),
                "question_natural_language": f"Question {i}?",
            }
            for i in (1, 2)
        ]
        self.assertEqual(missing(graph(rows)), {"s"})
        self.assertEqual(missing(graph(rows, True)), set())

    def test_ordered_dependencies(self):
        prompts = {1: ("Q", ()), 2: ("Q", (1,)), 3: ("Q", (2,))}
        self.assertEqual(gated(prompts, {1: "Yes", 2: "yes", 3: "yes"}), 0)
        self.assertEqual(gated(prompts, {1: "yes", 2: "yes", 3: "no"}), 2 / 3)

    def test_transcript(self):
        qs = {
            "a": {1: ("First, or second?", ()), 2: ("First, or second?", (1,))},
            "b": {2: ("Skipped?", (1,))},
        }
        details = ["b.png, (0, 0, 1, 1), Skipped?, yes"]
        for y in range(2):
            for x in range(2):
                for answer in ("yes" if y else "no", "yes"):
                    details.append(
                        f"a.png, {(x, y, x + 1, y + 1)}, First, or second?, {answer}"
                    )
        summary = ["a.png, 0.0, 0.0, 1.0, 1.0, 0.5", "DPG-Bench score: 50.0"]
        result = audit(qs, details, summary, 1)
        self.assertEqual(result["score_on_scored_grids"], 50)
        self.assertEqual(result["skipped_for_missing_parent"], ["b"])
        for partial in [details[:-1], details[1:], details + details[-1:]]:
            with self.assertRaises(ValueError):
                audit(qs, partial, summary, 1)
        for wrong in [
            summary[1:],
            summary + summary[:1],
            [summary[0], "DPG-Bench score: 51.0"],
        ]:
            with self.assertRaises(ValueError):
                audit(qs, details, wrong, 1)
