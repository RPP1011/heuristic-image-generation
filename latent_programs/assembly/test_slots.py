import json
import unittest
from pathlib import Path

import numpy as np

from .local import FILE, Local
from .part_edit import articulate
from .range_program import decode
from .range_words import unpack
from .slots import Concept, Frequencies, Graph, Slot, expand


def concept(i, *children):
    return Concept(i, children, (), {}, {}, {})


class Expansion(unittest.TestCase):
    def test_repeated_type_distinct_roles(self):
        graph = {i: concept(i) for i in (112, 251, 307)}
        graph[42] = concept(42, Slot(112, 0), Slot(251, 1), Slot(251, 2), Slot(307, 3))
        graph[251] = concept(251, Slot(112, 0))
        nodes = dict(expand(graph, 42))
        self.assertIs(nodes[1,], nodes[2,])
        self.assertIs(nodes[1, 0], nodes[2, 0])
        self.assertEqual(len(nodes), 7)

    def test_invalid(self):
        for root in [
            concept(42, Slot(42, 0)),
            concept(42, Slot(1, 0), Slot(2, 0)),
            concept(43),
        ]:
            with self.assertRaises(ValueError):
                expand({42: root}, 42)


class Table(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FILE) as weights:
            model = Local(weights)
        program = json.loads(Path("run/assembly_supports.json").read_text())["program"]
        cls.code = bytes.fromhex(program["after"])
        cls.g = Graph(model, cls.code, Frequencies(model.index))
        cls.xyz, cls.ids = decode(model, cls.code)

    def test_replay_and_scopes(self):
        self.assertEqual(self.code, self.g.code())
        shared, mask = self.g.edit(type_id=16)
        self.assertEqual(mask.sum(), 515)
        np.testing.assert_array_equal(mask, self.ids != 2)
        np.testing.assert_array_equal(shared[~mask], self.xyz[~mask])
        for role in (0, 1, 3, 4):
            one, selected = self.g.edit(path=(role,))
            original, ref, _ = articulate(self.xyz, self.ids, role, [0, 0, -32])
            np.testing.assert_array_equal(selected, ref)
            np.testing.assert_array_equal(one, original)
            np.testing.assert_array_equal(one[selected], shared[selected])
            np.testing.assert_array_equal(one[~selected], self.xyz[~selected])
            self.assertEqual(selected.sum(), 128 if role == 4 else 129)

    def test_fill(self):
        row = next(p for p in self.g.predictions if p["address"] == 0)
        expected, mode = unpack(self.code)
        expected[0, -1] = np.argmax(row["distributions"]["geometry"])
        actual, new_mode = unpack(self.g.fill((0,)))
        self.assertEqual(mode, new_mode)
        np.testing.assert_array_equal(expected, actual)

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            self.g.edit(path=(0,), type_id=16)
        with self.assertRaises(KeyError):
            self.g.edit(path=(3, 3))
