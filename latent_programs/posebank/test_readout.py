"""Synthetic poses only. No gallery or fitted model is accessed."""

import json
import unittest
from unittest.mock import Mock

import numpy as np

from .readout import (
    DEVELOPMENT,
    SHOTS,
    WORDS,
    N,
    evaluate,
    human_vectors,
    render_vectors,
    sketch,
)


class ReadoutTest(unittest.TestCase):
    def test_settings_and_noun_resampling(self):
        rng = np.random.default_rng(103)
        strokes = rng.integers(24, 220, (N, 2, 7))
        data = {
            w: [[stroke.tolist()]] * SHOTS
            for w, stroke in zip(WORDS, strokes, strict=True)
        }
        path = Mock()
        path.read_text.return_value = json.dumps(data)
        gallery = human_vectors(path)

        # Shift the queries only. Allow small affine interpolation differences.
        correct = np.stack([sketch([(s + 12).tolist()]) for s in strokes])
        wrong = np.roll(correct, 1, axis=0)
        blank = np.full_like(correct, 255)
        bank = np.stack([correct, wrong, correct, correct, blank], axis=1)
        bank[: len(DEVELOPMENT), 2:4] = wrong[: len(DEVELOPMENT), None]
        scramble = np.stack([correct, wrong, wrong, blank], axis=1)
        archive = {
            "words": np.array(WORDS),
            "original": correct,
            "bank": bank,
            "scrambled": scramble,
        }
        vectors = next(render_vectors(archive))
        self.assertTrue(np.all((vectors[:, 0] * gallery[:, 0]).sum(axis=1) > 0.9999))
        result = evaluate(archive, gallery[:, :1], gallery)
        json.dumps(result, allow_nan=False)
        for word, row in result["per_word"].items():
            fresh = word not in DEVELOPMENT
            self.assertTrue(row["original"]["hit"])
            self.assertEqual(
                [x["hit"] for x in row["bank"]], [True, False, fresh, fresh, False]
            )
            self.assertEqual(
                [x["hit"] for x in row["scrambled"]], [True, False, False, False]
            )
            self.assertEqual(row["bank"][-1]["top1"], 1 / N)
            self.assertEqual(row["bank"][-1]["top5"], 5 / N)
        for name, delta in (("development", -0.25), ("fresh", 0.25)):
            split = result["splits"][name]
            gap = next(
                p
                for p in split["pairs"]
                if (p["left"], p["right"]) == ("mixed", "scrambled")
            )
            # Constant difference per noun, so the paired interval must collapse.
            self.assertEqual(
                gap["left_minus_right"]["top1"],
                {"estimate": delta, "ci95": [delta, delta]},
            )

    def test_bad_archive(self):
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            next(render_vectors({"words": np.array(WORDS[::-1])}))
        with self.assertRaisesRegex(ValueError, "original"):
            next(
                render_vectors(
                    {"words": np.array(WORDS), "original": np.zeros((N, 128, 128))}
                )
            )


if __name__ == "__main__":
    unittest.main()
