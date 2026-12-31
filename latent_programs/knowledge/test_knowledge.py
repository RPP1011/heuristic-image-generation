"""Synthetic counterexamples and frozen-pilot checks. No network, accounts or raw data."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from codec import heldout

from .calibrate import describe
from .fit import train
from .grounding import auc
from .model import MISSING, NAMES, Knowledge, conceal, query
from .observations import FIELDS, Event, aligned, events, partition, reserved
from .render import Program, base, decoder, generate, intervene, replay
from .study import OUT, interval


def sample(i, w, prev, y):
    return Event(str(i), w, prev, MISSING, (y, y, y, y, y), MISSING, str(i), 0, 0, 0, 1)


class ObservationTest(unittest.TestCase):
    def test_words_are_not_sorted_or_deduplicated(self):
        d = {
            "timed_caption": [
                {"utterance": "Zulu red red", "start_time": 0, "end_time": 1},
                {"utterance": "alpha", "start_time": 1, "end_time": 2},
            ],
            "traces": [
                [
                    {"x": x, "y": 0.1, "t": t}
                    for t, x in ((0, 0.1), (0.3, 0.3), (0.5, 0.9), (1, 0.8), (2, 0.3))
                ]
            ],
        }
        rows = list(events("s", d, np.zeros((1, 32, 32, 5), np.uint8), "n"))
        self.assertEqual([r.word for r in rows], ["zulu", "red", "red", "alpha"])
        self.assertEqual(rows[0].samples, 3)
        self.assertEqual(rows[0].x, 9)
        self.assertEqual(rows[2].history, MISSING)
        self.assertEqual(rows[3].previous, "red")
        self.assertEqual(rows[3].x, 25)
        self.assertEqual(rows[3].history, rows[0].values)
        self.assertEqual(rows[3].values[-1], -1)

    def test_keyframes_and_clock_offsets(self):
        row = {
            "recording_start_time_ms_since_epoch": 10000,
            "time_alignment": [
                {"start_ms": 10, "end_ms": 50, "referenced_word": "Token"}
            ],
            "traces": [
                [
                    {"x": 0.5, "y": 0.7, "time_ms_since_epoch": t, "kf_idx": k}
                    for t, k in [
                        (10001, 0),
                        (10010, 1),
                        (10012, 2),
                        (10040, 1),
                        (10050, 0),
                    ]
                ]
            ],
        }
        self.assertEqual(next(aligned(row, True))[2:6], (1, 16, 22, 2))
        grid = np.zeros((3, 32, 32, 5), np.uint8)
        grid[1, :, :, 0] = 31
        event = next(events("x", row, grid, "n", np.full((2, 128, 128, 2), 3)))
        self.assertEqual(event.values[1], 48)
        self.assertEqual(event.values[-1], 8)
        row["actor_name"] = "should never enter features"
        self.assertEqual(
            event, next(events("x", row, grid, "n", np.full((2, 128, 128, 2), 3)))
        )

    def test_bad_codes_and_unaligned(self):
        with self.assertRaises(ValueError):
            query("token", history=(16, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            query("token", history=(1, 2))
        self.assertEqual([], list(aligned({"timed_caption": [], "traces": []}, False)))

    def test_reserved_mask_and_split(self):
        hidden = next(f"word{i}" for i in range(100) if reserved(f"word{i}"))
        self.assertFalse(conceal(sample(1, "x", hidden, 1)).previous)
        self.assertEqual(partition("coco/123", True), "test")
        self.assertEqual(len({partition("ovis/abc") for _ in range(20)}), 1)


class LearningTest(unittest.TestCase):
    def test_no_target_leak(self):
        m = Knowledge()
        a = sample(1, "first", "prefix", 1)
        b = sample(2, "first", "prefix", 0)
        m.observe([a])
        for f in FIELDS:
            np.testing.assert_array_equal(*m.batch(f, [a, b]))
            np.testing.assert_allclose(m.predict(f, "missing"), m.priors[f])
        self.assertTrue(m.explain("place", "missing")["unknown"])
        self.assertFalse(m.explain("place", "first")["unknown"])

    def test_source_identity_and_cache(self):
        m = Knowledge()
        x = sample(1, "x", "a", 2)
        m.observe([x])
        start = m.predict("color", "x")
        m.predict("color", "x")[2] = 42
        np.testing.assert_array_equal(start, m.predict("color", "x"))
        with self.assertRaises(ValueError):
            m.revise([x])
        m.revise([sample(i, "x", "b", 0) for i in range(2, 10)])
        self.assertLess(m.predict("color", "x")[2], start[2])
        self.assertIn("color", m.revisions[0]["before_update"])

    def test_rule_creation_and_retirement(self):
        program = {f: [0, 0, 0, 0, 0, 0, 255, 0] for f in FIELDS}
        m = Knowledge(program)
        m.observe([sample(i, "item", "left", 0) for i in range(40)])
        change = m.revise([sample(i, "item", "right", 1) for i in range(40, 80)])
        self.assertEqual(len(change["changes"]["color"]["split"]), 2)
        self.assertGreater(
            m.predict("color", "item", "right")[1],
            m.predict("color", "item", "left")[1],
        )
        change = m.revise(
            [sample(i, "item", "right", 0) for i in range(80, 120)]
            + [sample(i, "item", "left", 1) for i in range(120, 160)]
        )
        self.assertEqual(len(change["changes"]["color"]["merged"]), 2)
        np.testing.assert_allclose(
            m.predict("color", "item", "right"), m.predict("color", "item", "left")
        )

    def test_missing_targets(self):
        m = Knowledge()
        m.observe([replace(sample(1, "item", "", 1), values=(1, 2, 1, -1, -1))])
        self.assertTrue(m.explain("motion", "item")["unknown"])
        self.assertEqual(m.tables["motion"][0].data.sum(), 0)

    def test_permutation_of_token_names(self):
        examples = [sample(i, str(i % 7), str(i % 2), i % 3) for i in range(80)]
        a, b = Knowledge(), Knowledge()
        a.observe(examples)
        b.observe(
            [
                replace(e, word="renamed" + e.word, previous="renamed" + e.previous)
                for e in examples
            ]
        )
        for f in FIELDS:
            np.testing.assert_allclose(
                a.predict(f, "5", "1"), b.predict(f, "renamed5", "renamed1")
            )

    def test_checkpoint_and_additivity(self):
        items = [sample(i, str(i % 3), str(i % 7), i % 2) for i in range(120)]
        a, b = Knowledge(), Knowledge()
        a.observe(items)
        b.observe(items[:60])
        b.revise(items[60:])
        with tempfile.TemporaryDirectory() as root:
            name = Path(root) / "test.npz"
            b.save(name)
            c = Knowledge.load(name)
        self.assertEqual(c.revisions, b.revisions)
        for f in FIELDS:
            np.testing.assert_allclose(a.hypotheses(f, items), c.hypotheses(f, items))

    def test_ridge_uses_only_aggregates(self):
        m = Knowledge()
        items = [sample(i, "private", "prefix", i % 2) for i in range(40)]
        m.observe(items[:20])
        raw = json.dumps(describe(m, items[20:])).encode()
        self.assertNotIn(b"private", raw)
        for r in train(raw)["rules"].values():
            self.assertEqual(sum(r["weights"]), 255)
            self.assertLessEqual(r["objective"], min(r["single"]))

    def test_distributions_explain_their_own_votes(self):
        m = Knowledge.load(OUT / "memory.npz")
        for field in FIELDS:
            q = m.explain(field, "road", "the")
            votes = np.array([q["votes"][k] for k in NAMES])
            np.testing.assert_allclose(votes.sum(1), 1)
            weights = np.array([q["program"][k] for k in NAMES]) / 255
            np.testing.assert_allclose(weights @ votes, q["distribution"])


class EvaluationTest(unittest.TestCase):
    def test_checkpoint_sources_and_coverage(self):
        model = Knowledge.load(OUT / "memory.npz")
        study = json.loads((OUT / "study.json").read_text())
        self.assertEqual(
            len(model.sources),
            sum(
                n
                for key, n in study["sources"].items()
                if key.split("/")[-1] in ("fit", "revision")
            ),
        )
        for source in model.sources:
            corpus, key = source.split("/")
            self.assertIn(corpus, ("coco", "ovis"))
            self.assertIn(partition(source), ("fit", "revision"))
            if corpus == "coco":
                self.assertFalse(heldout(int(key)))
        edits = json.loads((OUT / "interventions.json").read_text())
        self.assertEqual({r["word"] for r in edits["cases"]}, set(model.words) - {""})
        self.assertEqual(len(edits["cases"]), study["training_terms"])
        self.assertEqual(
            sum(not r["swap"] for r in edits["cases"]), edits["identical_substitutions"]
        )

    def test_frozen_fit(self):
        self.assertEqual(
            train((OUT / "statistics.json").read_bytes()),
            json.loads((OUT / "program.json").read_text()),
        )
        model = Knowledge.load(OUT / "memory.npz")
        self.assertEqual(
            model.program,
            {
                k: v["weights"]
                for k, v in json.loads((OUT / "program.json").read_text())[
                    "rules"
                ].items()
            },
        )

    def test_paired_scores(self):
        units = np.array(["a", "b", "b"])
        self.assertEqual(
            interval(np.ones(3), units, np.array([0, 0, 1])), [1.0, 1.0, 1.0]
        )
        m = np.array([True, False, True, False])
        for heat, expected in [(m, 1), (~m, 0), (np.ones(4), 0.5)]:
            self.assertEqual(auc(heat, m), expected)

    def test_manual_and_local_edit(self):
        p = Program(23, (17, 18, 49, 50), (4, -2, 1), 1)
        z, im = replay(p)
        origin = base(p.seed)
        mask = np.zeros(1024, bool)
        mask[list(p.cells)] = True
        self.assertTrue(np.any(z != origin))
        np.testing.assert_array_equal(
            z.reshape(-1, 5)[~mask], origin.reshape(-1, 5)[~mask]
        )
        pixels = mask.reshape(32, 32).repeat(4, 0).repeat(4, 1)
        np.testing.assert_array_equal(im[~pixels], decoder().decode(origin)[~pixels])
        np.testing.assert_array_equal(im, replay(Program(**vars(p)))[1])

    def test_binding_survives_substitution(self):
        m = Knowledge.load(OUT / "memory.npz")
        p = generate(m, "first")
        q = intervene(m, p, "unseenunknown")
        self.assertEqual(q.cells, p.cells)
        self.assertEqual(q.rgb_delta, (0, 0, 0))
        np.testing.assert_array_equal(replay(q)[0], base(q.seed))
        with self.assertRaises(ValueError):
            replace(q, cells=(1024,))
        with self.assertRaises(ValueError):
            replace(q, seed=-1)
        with self.assertRaises(ValueError):
            intervene(m, p, "two words")
        self.assertEqual(generate(m, "FIRST"), p)


if __name__ == "__main__":
    unittest.main()
