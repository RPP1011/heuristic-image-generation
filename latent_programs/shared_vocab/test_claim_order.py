"""Check visible ownership independently of the candidate detectors."""

import unittest

import numpy as np

from .claim_order import resolve
from .test_scene_checks import SHAPE, SIZE, fixture


def piece(role, bounds, parent=None):
    a, b, r, d = bounds
    part = {"role": role}
    if parent is not None:
        part["parent"] = parent
    return part, np.array([[a, b], [r, b], [r, d], [a, d]], float), "example"


class OwnershipTests(unittest.TestCase):
    def test_move_foliage_only_with_its_branch(self):
        rows = [
            *fixture(),
            piece("bicycle", (68, 55, 122, 92)),
            piece("plant", (50, 25, 96, 57)),
            piece("branch", (77, 57, 81, 73), 3),
        ]
        ordered = resolve(rows, SIZE, SHAPE)
        self.assertEqual(
            [(p["role"], p.get("parent")) for p, _, _ in ordered],
            [
                ("plant", None),
                ("branch", 0),
                ("person", None),
                ("person_head", 2),
                ("bicycle", None),
            ],
        )
        self.assertEqual(rows[-1][0]["parent"], 3)
        self.assertIs(resolve(ordered, SIZE, SHAPE), ordered)
        self.assertIs(resolve(rows, SIZE, SHAPE, foliage=False), rows)

    def test_preserve_separate_claims(self):
        for name, bounds in [
            ("plant", (4, 1, 24, 80)),
            ("bottle", (68, 40, 95, 60)),
            ("sports_ball", (87, 15, 98, 22)),
            ("bowl", (18, 4, 140, 113)),
            ("bed", (66, 12, 95, 101)),
        ]:
            rows = [*fixture(), piece(name, bounds)]
            self.assertIs(resolve(rows, SIZE, SHAPE), rows)

    def test_conflicting_crown_removes_all_and_only_its_descendants(self):
        rows = [
            *fixture(),
            piece("leg", (68, 78, 80, 90), 0),
            piece("bottle", (74, 14, 86, 52)),
            piece("cap", (76, 14, 84, 15), 3),
        ]
        for factor in [1, 4]:
            src = [(a, q * factor, t) for a, q, t in rows]
            revised = resolve(src, factor * SIZE, SHAPE)
            self.assertEqual([a["role"] for a, _, _ in revised], ["bottle", "cap"])
            self.assertEqual(revised[1][0]["parent"], 0)
            self.assertIs(resolve(src, factor * SIZE, SHAPE, reject=False), src)
