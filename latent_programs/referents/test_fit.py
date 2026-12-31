"""Fixture tests for fitting and scoring. No dataset required."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from seams.cut import predict as previous

from .memory import index, prior, rule, summarize
from .score import auc, presence
from .speech import cues, training
from .support import competition, predict, scale_factor, shifted


def scene(seed=75):
    rng = np.random.default_rng(seed)
    image = rng.integers(50, 86, (55, 76, 3), dtype="uint8")
    image[14:42, 18:41, 0] += 103
    record = [
        [
            ["a", 100, 300],
            ["shape", 300, 800],
            ["beside", 900, 1400],
            ["stone", 1600, 2100],
        ],
        [
            [
                [t, 1450 + t % 310, 1820 + t % 530] if t < 950 else [t, 3720, 95]
                for t in range(25, 2300, 30)
            ]
        ],
    ]
    event, cue = next(cues([record], {"shape"}))
    return image, record, event, cue


class TestFit(unittest.TestCase):
    def test_speech(self):
        im, row, event, (x, rivals) = scene()
        self.assertEqual(event[0], "shape")
        self.assertEqual(rivals.shape, (1, 3))
        self.assertEqual(training([row, row], {"shape"})[:, -1].tolist(), [1, 1])
        self.assertEqual(training([row], {"shape"})[:, -1].tolist(), [0])
        self.assertEqual(len(x), len(rule()))
        center = np.array([31, 28])
        field = competition(rivals, center, im.shape[:2], np.array([16, 17]))
        self.assertGreater(field[1, -5], field[28, 31])

    def test_leave_one_out(self):
        cv2.setNumThreads(1)
        im, _, e, cue = scene()
        score = cue[0] @ rule()
        x = summarize(index(im), e, score)
        y = summarize(index(scene(42)[0]), e, score)
        totals = {"shape": x + 2 * y, "different": 3 * y}
        self.assertIs(shifted(totals, "shape"), totals["different"])
        with patch("referents.support.memory", return_value=totals):
            mask, contrast, gap = predict(im, e, cue, "fit", training=True)
            self.assertAlmostEqual(gap, 0)
            self.assertTrue(np.isfinite(contrast))
        with patch("referents.support.memory", return_value={**totals, "shape": 2 * y}):
            proposals = predict(im, e, cue, "fit", controls=True)
            self.assertEqual(len(proposals), 6)
            np.testing.assert_array_equal(mask, proposals[-1])
            np.testing.assert_array_equal(proposals[0], previous(im, e))
        size, _ = prior(x + y)
        self.assertLess(scale_factor(size, 20), scale_factor(size + 0.3, 20))

    def test_ties(self):
        valid = np.array([True, True, False, False])
        x = np.array([0, 1, 0, 0])
        self.assertEqual(auc(x, valid), 0.75)
        report = presence(
            np.array(["a"] * 4 + ["b"] * 4),
            np.tile(np.column_stack([x, -x]), (2, 1)),
            {"a"},
            np.tile(valid, 2),
        )
        self.assertEqual(report["by_word"], {"a": [0.75, 0.25, -0.5]})
