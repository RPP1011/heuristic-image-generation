"""Local figure proposals, cross-scale support and editable ownership."""

import unittest

import numpy as np

from . import near_shape as ns
from .coverage_study import combine, local_people


def observation(x, h=20, y=30, crown=3.6):
    checks = (0, 0, 0, crown, 0.1, 0.1, 0.7)
    return (x, y, h, 0.1, 0.1, checks, checks, (x - 0.5, y + 1.5, 3))


class LocalPeople(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((96, 160), 130, dtype="u1")
        self.size = np.array(self.gray.shape[::-1])
        self.points = [observation(40, 42), observation(80, 42)]
        self.mirrored = [observation(120, 42), observation(80, 42)]

    def test_do_not_promote_texture(self):
        noise = np.random.default_rng(321).integers(0, 256, self.gray.shape, dtype="u1")
        rails = self.gray.copy()
        rails[:, ::5] = 30
        for g in (self.gray, noise, rails, rails.T, self.gray[:6]):
            self.assertEqual(ns.detect(g, None, [], np.array(g.shape[::-1])), [])

    def test_measurements_are_independent(self):
        g = np.random.default_rng(19).integers(0, 256, self.gray.shape, dtype="u1")
        positions = [(11, 13, 24), (24, 0, 11), (56, 17, 42)]
        rows = ns.describe(g, positions)
        self.assertEqual(rows.shape, (3, 341))
        for row, pos in zip(rows, positions, strict=True):
            np.testing.assert_allclose(
                row, ns.describe(g, [pos])[0], rtol=1e-5, atol=1e-5
            )

    def test_threshold_paths(self):
        model = {
            "intercept": -0.5,
            "checks": [[[1, 3, 1, 2], 0.5, 2.5], [[0, 4, 1, 2], -1, 0]],
        }
        self.assertEqual(ns.evaluate(np.array([[4, 3], [5, 4]]), model), [-1, 2])
        self.assertEqual(
            set(ns.parameters()), {"intercept", "template", "narrow", "bias", "checks"}
        )

    def test_evidence_must_agree(self):
        left, right = observation(40), observation(60)
        self.assertFalse(ns.same(left, left))
        self.assertTrue(ns.same(left, observation(40, 24)))
        self.assertFalse(ns.same(left, observation(40, 35)))
        self.assertTrue(ns.peers(left, right))
        for weak in (
            left,
            observation(60, 42),
            observation(60, y=60),
            observation(60, crown=1),
        ):
            self.assertFalse(ns.peers(left, weak))
        self.assertFalse(ns.paired(self.gray, None, [left], []))
        self.assertEqual(
            len(
                ns.paired(
                    self.gray, None, [left, observation(40, 24)], [observation(120)]
                )
            ),
            1,
        )

    def test_reflection_restores_positions(self):
        pair = [observation(40), observation(40, 24)]
        single = [observation(120)]
        self.assertFalse(ns.paired(self.gray, None, pair, []))
        normal = ns.paired(self.gray, None, pair, single)
        mirror = ns.paired(self.gray, None, single, pair)
        self.assertEqual(len(mirror), 1)
        self.assertEqual(normal[0][2]["confirmation"], "scale")
        self.assertTrue(mirror[0][2]["mirrored"])
        for (label, q), (other, r) in zip(normal[0][1], mirror[0][1], strict=True):
            self.assertEqual(label, other)
            np.testing.assert_allclose(q, r * [-1, 1] + [1, 0])

    def test_small_neighbors_are_insufficient(self):
        short = [observation(40), observation(60)]
        mirror = [observation(120), observation(100)]
        self.assertFalse(ns.paired(self.gray, None, short, mirror))

    def test_parent_indices_and_protection(self):
        prior = [
            (
                {"role": "sky", "form": "paper"},
                np.array([[0, 0], [150, 0], [150, 90]]),
                "sky",
            )
        ]
        found = ns.paired(self.gray, None, self.points, self.mirrored)
        self.assertEqual(len(found), 2)
        result = ns.insert(prior, self.size, found, trace=True)
        self.assertEqual(len(prior), 1)
        self.assertIs(prior[0], result[0])
        self.assertIs(result, ns.insert(result, self.size, found))
        for j, (part, q, info) in enumerate(result[1:], 1):
            self.assertEqual(info["confirmation"], "neighbor")
            self.assertTrue(info["uncertain"])
            self.assertTrue(((q >= 0) & (q <= self.size)).all())
            if part["role"] == "person":
                base = j
            else:
                self.assertEqual(part["parent"], base)
        lo, hi = np.array([37, 30]), np.array([43, 50])
        self.assertTrue(ns.occupied(result, lo, hi))
        self.assertFalse(ns.occupied(prior, lo, hi))
        full = prior * 95
        self.assertIs(full, ns.insert(full, self.size, found))

    def test_audit_preserves_preceding_modes(self):
        original = {"before": [], "tested": [], "size": self.size.tolist()}
        found = ns.paired(self.gray, None, self.points, self.mirrored)
        rec = local_people(original, found)
        self.assertEqual(combine(rec, "before"), [])
        self.assertEqual(combine(rec, "all_candidates"), [])
        roots = [part for part, _, _ in combine(rec, "after") if "parent" not in part]
        self.assertEqual([p["role"] for p in roots], ["person", "person"])
        self.assertIs(rec, local_people(rec, []))
