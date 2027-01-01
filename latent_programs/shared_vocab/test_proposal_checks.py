"""Check withheld geometry, nested edits and independent instances."""

import unittest

import numpy as np

from . import junction_shape, softtoy_shape
from . import proposal_checks as pc
from .shape_search import insert_families
from .test_junction_shape import junction
from .test_plush_shape import _scene


class SupportTests(unittest.TestCase):
    def test_lattice_rejection(self):
        g = junction()
        items = junction_shape.detect(g)
        clear = pc.supported(g, items, [])
        self.assertEqual(len(clear), 2)
        g[8:25, ::2] = 30
        g[49:80, ::2] = 35
        self.assertFalse(pc.supported(g, items, []))

    def test_two_cropped_edges(self):
        for x, y, want in [
            (0.9, 0.9, True),
            (0.9, 1, True),
            (1, 0.95, True),
            (1, 1, False),
        ]:
            self.assertEqual(
                pc.supported_body(np.array([[0.2, 0.3], [x, 0.3], [x, y], [0.2, y]])),
                want,
            )

    def test_face_links_follow_head_after_existing_layers(self):
        scene = _scene(18, ears=())
        measurements = pc.supported(scene, [], softtoy_shape.detect(scene))
        self.assertEqual(len(measurements), 1)
        q = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], float)
        old = [
            ({"role": "wall"}, q, "wall"),
            ({"role": "person"}, q, "test"),
            ({"role": "person_head", "parent": 1}, q, "test"),
        ]
        layers = insert_families(old, np.array(scene.shape[::-1]), measurements)
        self.assertEqual(
            [a["role"] for a, _, _ in layers],
            [
                "wall",
                "teddy_bear",
                "bear_head",
                "eye",
                "eye",
                "nose",
                "person",
                "person_head",
            ],
        )
        self.assertEqual(
            [a.get("parent") for a, _, _ in layers], [None, None, 1, 2, 2, 2, None, 6]
        )
        self.assertEqual(old[-1][0]["parent"], 1)
        for bad in [-1, 1, 2]:
            with self.assertRaises(ValueError):
                insert_families(
                    [],
                    np.array([1, 1]),
                    [(1, [("teddy_bear", q), ("eye", q, bad)], "test", {})],
                )

    def test_vessel_supersedes_only_an_unbound_duplicate(self):
        size = np.array([160, 120])
        q = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.4], [0.1, 0.4]])
        cup = [(1, [("cup", q), ("cup_handle", q + 0.1)], "rim", {})]
        panel = ({"form": "panel"}, q * size, "panel")
        other = ({"role": "person"}, q * size, "person")
        child = ({"role": "person_head", "parent": 1}, q * size, "head")
        rows = [panel, other, child]
        result = pc.place(rows, size, cup)
        self.assertEqual(
            [r.get("role") for r, _, _ in result],
            ["cup", "cup_handle", "person", "person_head"],
        )
        self.assertEqual([r.get("parent") for r, _, _ in result], [None, 0, None, 2])
        self.assertIs(pc.place(rows, size, []), rows)
        for surface in [
            [panel, ({"role": "window_pane", "parent": 0}, q * size, "child")],
            [other, ({"form": "panel", "parent": 0}, q * size, "child")],
            [({"form": "panel", "role": "tv"}, q * size, "tv")],
            [({"form": "panel"}, (q + 0.08) * size, "partial overlap")],
            [({"form": "panel"}, 2 * q * size, "large panel")],
        ]:
            self.assertEqual(len(pc.place(surface, size, cup)), 2 + len(surface))
