"""Offline invariants for training, out-of-fold evaluation and genuine fresh lessons."""

import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from knowledge.fetch import digest
from knowledge.observations import reserved
from knowledge.render import base, replay

from .decode import decode, latent, project, quantized
from .edit import write
from .evaluate import intervals, score
from .features import DIM, SLICES, describe
from .fidelity import compare
from .fit import train
from .index import examples, questions
from .masks import assign
from .model import OUT, Learner, address_pair, contrasts, dictionary, fold, keys, role
from .prepare import aggregate


def example(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 32, size=(32, 32, 5), dtype=np.uint8)
    z[..., 4] %= 16
    return z


class DataTest(unittest.TestCase):
    def test_sampling(self):
        d = {
            "timed_caption": [
                {"start_time": i, "end_time": i + 1, "utterance": w}
                for i, w in enumerate(["xray xray", "near", "far"])
            ],
            "traces": [
                [
                    {"x": x, "y": 0.3, "t": j + 0.5}
                    for j, x in enumerate([0.1, 0.12, 0.85])
                ]
            ],
        }
        a = list(questions(d, False, 3))
        for _, _, (y, x, v, u) in a:
            self.assertGreaterEqual((y - v) ** 2 + (x - u) ** 2, 64)
        d["timed_caption"][2]["utterance"] = "albatross"
        self.assertEqual([r[2] for r in questions(d, False, 3)], [r[2] for r in a])
        data = list(examples("source", [d, d], example()[None]))
        self.assertEqual([r[0] for r in data], ["xray", "near", "albatross"])
        for _, (_, y, x, v, u), delta in data:
            np.testing.assert_array_equal(
                delta, address_pair(example(), (x, y), (int(u), int(v)))
            )

    def test_support_order(self):
        names = np.array(["one", "two"])
        source = np.array(["d", "b", "c", "a"])
        triplet = (
            source,
            np.array(["one", "two", "two", "two"]),
            np.arange(DIM * 4, dtype=np.int16).reshape(4, DIM),
        )
        a = aggregate(names, triplet, [1, None])
        b = aggregate(names, tuple(d[::-1] for d in triplet), [1, None])
        np.testing.assert_array_equal(a[1].sums, b[1].sums)
        np.testing.assert_array_equal(a[None].n, [1, 3])

    def test_folds(self):
        for j in range(200):
            name = str(j)
            self.assertEqual(fold(name) == 0, reserved(name))
            roles = [role(i, name) for i in range(5)]
            self.assertEqual(roles.count("held"), 1)
            self.assertEqual(roles.count("calibrate"), 2)
            self.assertEqual(roles.count("basis"), 2)

    def test_ordered_axis_is_real(self):
        z = example()
        a = describe(z)
        b = describe(z[::-1])[::-1]
        self.assertEqual(a.shape, (32, 32, DIM))
        np.testing.assert_array_equal(a[..., SLICES["tone"]], b[..., SLICES["tone"]])
        # Vertical reversal must negate the above/below color comparison.
        j = SLICES["axis"].start
        np.testing.assert_allclose(a[..., j : j + 24], -b[..., j : j + 24], atol=1)


class LearnedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Learner()

    def test_fit_is_replayable(self):
        data = (OUT / "statistics.json").read_bytes()
        self.assertEqual(train(data), self.m.program)
        for weights in self.m.program["folds"]:
            for i, column in enumerate(self.m.program["columns"]):
                if column.startswith("shared/"):
                    self.assertEqual(weights["direct"][i], 0)
                if column.endswith(("/axis", "/extent")):
                    self.assertEqual(weights["pooled"][i], 0)

    def test_no_held_word_in_basis(self):
        memory = self.m.initial
        held = np.array([fold(w) == 0 for w in memory.names])
        tampered = replace(memory, sums=memory.sums.copy())
        tampered.sums[held] = 123456
        for name, v in dictionary(tampered, 0).items():
            np.testing.assert_array_equal(v, self.m.maps[0][name])

    def test_compilation(self):
        m = self.m
        idx = next(i for i, n in enumerate(m.total.n) if n >= 24)
        word = m.total.names[idx]
        delta = address_pair(example(), (3, 4), (22, 28))
        k = keys(m.total.sums[[idx]], m.total.n[[idx]], m.maps[fold(word)])
        columns = contrasts(delta[None], [0], k)
        weights = m.program["folds"][fold(word)]["full"]
        val = float((columns @ np.array(weights) / 4096)[0])
        heat = m.locate(word, example())
        self.assertAlmostEqual(val, float(heat[4, 3] - heat[28, 22]), places=5)
        data = m.explain(word, example(), (3, 4), (22, 28))
        self.assertAlmostEqual(sum(data["contributions"].values()), val, places=5)

    def test_live_acquisition_and_retention(self):
        m = Learner()
        before = m.compile(m.total.names[10])
        a, b = (3, 4), (22, 28)
        self.assertEqual(
            m.explain("novel-1", example(), a, b)["probability_first"], 0.5
        )
        for i in range(4):
            z = example(i)
            for w in ("novel-1", "alias"):
                m.teach(w, z, a, b)
        np.testing.assert_array_equal(m.compile("novel-1"), m.compile("alias"))
        self.assertGreater(
            m.explain("alias", example(8), a, b)["probability_first"], 0.5
        )
        p = m.explain("alias", example(8), b, a)["probability_first"]
        self.assertAlmostEqual(
            p + m.explain("alias", example(8), a, b)["probability_first"], 1
        )
        old = m.compile("alias")
        m.teach("novel-1", example(9), b, a)
        self.assertFalse(np.array_equal(m.compile("novel-1"), old))
        np.testing.assert_array_equal(m.compile("alias"), old)
        np.testing.assert_array_equal(m.compile(m.total.names[10]), before)
        with self.assertRaises(ValueError):
            m.teach("novel-1", example(9), a, b)
        with self.assertRaises(ValueError):
            m.teach("outside", example(), (-1, 0), b)
        with self.assertRaises(ValueError):
            m.teach("nearby", example(), (22, 29), b)

    def test_unknown_has_no_field(self):
        np.testing.assert_array_equal(self.m.compile("unknown-nonce"), np.zeros(DIM))
        with self.assertRaises(ValueError):
            write(self.m, "unknown-nonce")
        bank = np.ones((2, DIM), np.float32)
        v = score(np.ones((2, DIM)), np.array([0, -1]), {"test": bank})["test"]
        self.assertEqual(v[1], 0)

    def test_new_term_edit_scope(self):
        m = Learner()
        m.teach("item-1", example(), (2, 5), (27, 26))
        p = write(m, "item-1")
        z, rgb = replay(p)
        keep = np.ones(1024, bool)
        keep[list(p.cells)] = False
        np.testing.assert_array_equal(
            z.reshape(-1, 5)[keep], base(p.seed).reshape(-1, 5)[keep]
        )
        self.assertFalse(np.array_equal(z, base(p.seed)))
        np.testing.assert_array_equal(rgb, replay(p)[1])

    def test_decoding_signed_evidence(self):
        m = Learner()
        m.teach("sample-a", example(2), (21, 27), (3, 3))
        m.teach("sample-b", example(2), (3, 3), (21, 27))
        a = decode(m, "sample-a")
        b = decode(m, "sample-b", strength=-2.5)
        self.assertEqual(a.shape, (32, 32, 5))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, decode(m, "sample-a"))
        before = decode(m, "sample-a", stage="unseen")
        np.testing.assert_array_equal(before, decode(m, "sample-a", strength=0))
        self.assertFalse(np.array_equal(before, a))
        with self.assertRaises(ValueError):
            decode(m, "unknown-name")
        # Absolute location has no channel in the reverse projection.
        place = np.zeros((1, DIM), np.float32)
        place[:, SLICES["place"]] = 1
        np.testing.assert_array_equal(project(place), 0)
        np.testing.assert_array_equal(latent(quantized(project(place)[0], 0)), before)

    def test_trace_probability(self):
        data = json.loads((OUT / "traces.json").read_text())
        for domain in data.values():
            for group in domain.values():
                for name, example in group.items():
                    p = 1 / (1 + np.exp(-2 * sum(example["effects"].values())))
                    self.assertAlmostEqual(p, example["probability"], places=5)
                    if name != "tie":
                        self.assertEqual(p > 0.5, name == "correct")

    def test_shared_input(self):
        self.assertEqual(
            json.loads((OUT / "manifest.json").read_text())["train"]["files"]["book"],
            digest(Path("run/book.npy")),
        )


class ScoringTest(unittest.TestCase):
    def test_paired_intervals(self):
        d = intervals({"gain": np.ones(4)}, ["a", "b", "b", "a"], ["c", "d", "d", "d"])
        np.testing.assert_allclose(d["gain"]["word"], [1, 1])
        np.testing.assert_allclose(d["gain"]["source"], [1, 1])

    def test_decode_control(self):
        x = np.ones((3, 81, 4), np.float32)
        cover = np.ones((3, 81), bool)
        d = compare(x, 2 * x, cover, x, -x)
        np.testing.assert_allclose(d, -compare(2 * x, x, cover, x, -x))
        self.assertTrue(np.all(d[:, 0] < 0))
        np.testing.assert_allclose(d[:, 0], d[:, 2], rtol=1e-5)

    def test_assignment_swap(self):
        a = np.arange(12) < 7
        b = np.arange(12) >= 5
        left = a[:, None].astype(float)
        right = b[:, None].astype(float)
        self.assertEqual(assign(a, b, left, right)[0], 1)
        self.assertEqual(assign(a, b, right, left)[0], 0)
        self.assertEqual(assign(a, b, right, right)[0], 0.5)
        self.assertIsNone(assign(a, a, left, right))


if __name__ == "__main__":
    unittest.main()
