"""Tests for linking, binding, localized scoring and blocked returns."""

import unittest
from unittest.mock import patch

import numpy as np

from . import strip, thread
from .thread_eval import METHODS, collect, evaluate


class TestThread(unittest.TestCase):
    def test_decode_and_bind(self):
        cloud, _, _, _ = strip.layout(2048)
        model = strip.read(strip.pack(cloud, np.full(len(cloud), 119, np.uint8)))
        points = np.random.default_rng(203).uniform(0, 127, (8, 2))
        code = thread.encode(points)
        self.assertEqual(len(bytes.fromhex(code)), 16)
        np.testing.assert_allclose(thread.decode(code), points, atol=0.25)
        ids = thread.bind(model, code)
        self.assertEqual(len(np.unique(ids)), 64)
        np.testing.assert_array_equal(
            model.cloud[ids, 5] >> 5, np.repeat(np.arange(8), 8)
        )
        with self.assertRaises(ValueError):
            thread.decode("ff" * 16)
        with self.assertRaises(ValueError):
            thread.encode(points[1:])

    def test_shift_routes(self):
        data = np.broadcast_to(
            np.arange(8, dtype=np.uint8)[:, None, None, None], (8, 128, 128, 3)
        )

        def flow(first, second):
            out = np.zeros((128, 128, 2), np.float32)
            out[:, :, 0] = int(second[0, 0, 0]) - int(first[0, 0, 0])
            return out

        clicks = np.array([[20, 40], [77, 70]])
        with patch("motion.thread.match.displacement", side_effect=flow):
            tracks, decisions = thread.track(data, clicks)
        for mode in ("direct", "chain", "consensus"):
            np.testing.assert_array_equal(
                tracks[mode][:, :, 0], clicks[:, 0, None] + np.arange(8) - 1
            )
        self.assertEqual(len(thread.routes(7)), 32)
        self.assertEqual(decisions[0][-1]["spread"], 0.0)

    def test_localized_score_needs_color_strength_and_instance(self):
        base = np.zeros((128, 128, 3), np.uint8)
        edit = base.copy()
        edit[15, 17] = [8, 0, 0]
        edit[17, 19] = [8, 0, 0]
        mask = np.zeros((128, 128), bool)
        mask[15, 17] = True
        self.assertEqual(evaluate(base, edit, [17, 15], mask)[:2], [0.5, 0.5])
        self.assertEqual(evaluate(base, edit, [70, 70], mask)[:2], [0.0, 0.5])
        self.assertEqual(evaluate(base, edit // 2, [17, 15], mask)[:2], [0.0, 0.0])

    def test_return_requires_suppression_and_reappearance(self):
        def view(t, seen, peak):
            scores = {m: [0.9, 0.95, 2, True, peak] for m in METHODS}
            return {
                "t": t,
                "rows": [
                    {
                        "scores": scores,
                        "seen": seen,
                        "blocked": not seen,
                        "dynamic": True,
                        "gap": [7],
                    }
                ],
            }

        scene = {
            "commands": [{}],
            "views": [view(5, False, 32), view(11, True, 80), view(17, True, 65)],
        }
        rows = collect(scene)
        self.assertEqual(len(rows["return"]), 1)
        self.assertEqual(rows["clean"][0][0], 0)
        self.assertEqual(rows["return_hit"][0][0], 1)
        scene["views"][0] = view(5, False, 6)
        self.assertEqual(collect(scene)["clean"][0][0], 1)
