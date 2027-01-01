"""Behavior and provenance controls for local directional votes."""

import json
import unittest

import cv2 as cv
import numpy as np

from tabby.program import transform
from vocab_evidence.features import unpad

from .catalog import ROOT
from .directional import GRID, TABLE, directions, propose, tables
from .library import Library
from .observe import Observer, read_image
from .shape_search import DIRECTIONS, SHOULDERS, selected

COUNTER = ROOT / "cache/inverse_frames/55398-frame.rgb.png"


class DirectionTest(unittest.TestCase):
    def test_direction_basis(self):
        gray = np.tile(np.arange(96, dtype="u1"), (96, 1))
        field = directions(gray)
        self.assertGreater(field[..., 0].max(), 0)
        self.assertEqual(field[..., 1:].max(), 0)
        np.testing.assert_allclose(field, directions(255 - gray), atol=2e-6)
        for weights in tables():
            self.assertEqual(weights.shape, (GRID, GRID, 6))
        for control in (gray, gray.T, gray * 0):
            self.assertFalse(list(propose(control)))

    def test_prune_families_and_reindex(self):
        def row(role, parent=None, rule=None, **stats):
            p = {"role": role}
            if parent is not None:
                p["parent"] = parent
            return p, np.zeros((3, 2)), {"rule": rule, **stats}

        rows = [
            row("panel"),
            row("person", rule=SHOULDERS, fit=0.97),
            row("person_head", 1),
            row("person", rule=DIRECTIONS, fit=3.6, repeat=1.12),
            row("leg", 3),
            row("person", rule=DIRECTIONS, fit=3.6, repeat=1.5),
            row("person_head", 5),
            row("leg", 5),
        ]
        parts = [r[0] for r in selected(rows, first=1)]
        self.assertEqual(
            [p["role"] for p in parts], ["panel", "person", "person_head", "leg"]
        )
        self.assertEqual([p["parent"] for p in parts[2:]], [1, 1])
        self.assertEqual(rows[-1][0]["parent"], 5)

    @unittest.skipUnless(COUNTER.exists(), "Local RGB example")
    def test_two_independently_editable_people(self):
        marks = json.loads(TABLE.with_name("marked_crowns.json").read_bytes())
        self.assertFalse(marks.get("55398"))
        rgb = read_image(COUNTER)
        gray = cv.cvtColor(unpad(rgb), cv.COLOR_RGB2GRAY)
        found = list(propose(gray))
        self.assertEqual(len(found), 2)
        for score, parts, info in found:
            self.assertAlmostEqual(
                sum(info["direction_votes"].values()), score, places=3
            )
            self.assertEqual([p[0] for p in parts[:2]], ["person", "person_head"])
        lib = Library()
        z, evidence = Observer(lib).encode(rgb, evidence=True)
        pieces = z["structure"]["pieces"]
        people = [i for i, p in enumerate(pieces) if p.get("role") == "person"]
        self.assertEqual(len(people), 2)
        for i in people:
            trace = evidence["source"]["measurements"][f"/structure/pieces/{i}"]
            self.assertTrue(trace["uncertain"])
            self.assertEqual(trace["rule"], DIRECTIONS)
            self.assertEqual(
                sum(
                    p.get("parent") == i and p.get("role") == "person_head"
                    for p in pieces
                ),
                1,
            )
        before = lib.expand(z)
        after = lib.expand(lib.edit(z, f"piece_{people[0] + 1}", move=[8, -8]))
        for i, p in enumerate(pieces):
            self.assertLessEqual(set(p), {"form", "outline", "role", "parent"})
            key = f"environment.{i}"
            delta = (
                transform(key, after["groups"]) - transform(key, before["groups"])
            )[:, 2]
            moved = i == people[0] or p.get("parent") == people[0]
            np.testing.assert_allclose(delta, [8, -8, 0] if moved else [0, 0, 0])
