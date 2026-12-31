"""Integration checks using the shipped weights, without reference surfaces."""

import unittest

import numpy as np
from scipy.spatial.distance import pdist

from . import range_program, range_words
from .local import FILE, Local, allocate, draw
from .part_edit import articulate, render_parts, revise
from .rotate_data import shell

BASE = bytes.fromhex("4d2de1012a5b1f03e1ec37045ebb435a579b157a")
SHARED = bytes.fromhex("4d2de1012a5b1f03e1ec37045ebb435b1554dca5")


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FILE) as w:
            cls.model = Local(w)
        cls.xyz, cls.ids = range_program.decode(cls.model, SHARED)

    def test_reuse_and_budget(self):
        parts, mode = range_words.unpack(SHARED)
        self.assertEqual(parts[:, 6].tolist(), [16, 16, 49, 16, 16])
        for m in [0, 1]:
            counts = range_program.counts(parts, m)
            self.assertTrue(np.all(counts > 0))
            self.assertEqual(counts.sum(), 2048)
        self.assertEqual(mode, 0)
        for i in [1, 3]:
            delta = range_program.frame(parts[i])[0] - range_program.frame(parts[0])[0]
            np.testing.assert_allclose(
                self.xyz[self.ids == 0] + delta, self.xyz[self.ids == i], atol=1e-15
            )
        for q in self.model.index[::40]:
            self.assertEqual(allocate(q).sum(), 2048)

    def test_encode_and_replay(self):
        raw, trace = range_program.encode(self.model, shell(self.xyz))
        self.assertEqual(len(raw), 20)
        self.assertEqual(len(trace["cuts"]), 4)
        xyz, ids = range_program.decode(self.model, raw)
        self.assertEqual(xyz.shape, (2048, 3))
        self.assertTrue((np.abs(xyz) <= 1).all())
        self.assertEqual(len(np.unique(ids)), 5)
        np.testing.assert_array_equal(xyz, range_program.decode(self.model, raw)[0])

    def test_change_two(self):
        xyz, ids, trace = revise(self.model, BASE, True, ["0=16", "1=16"])
        self.assertEqual(trace["after"], SHARED.hex())
        np.testing.assert_array_equal(xyz, self.xyz)
        old, _ = range_program.decode(self.model, BASE)
        # Shared stratification can hit identical cells in two densities.
        changed = (xyz != old).any(1)
        np.testing.assert_array_equal(np.unique(ids[changed]), [0, 1])
        np.testing.assert_array_equal(xyz[ids >= 2], old[ids >= 2])

    def test_readdress(self):
        records, mode = range_words.unpack(SHARED)
        records[0] = records[1]
        raw = range_words.pack(records, mode)
        xyz, ids, trace = revise(self.model, raw, True, ["0=53"])
        self.assertEqual(trace["old_to_new"], [1, 0, 2, 3, 4])
        self.assertEqual(ids[0], 1)
        self.assertEqual(len(xyz), 2048)

    def test_pivot(self):
        moved, mask, trace = articulate(self.xyz, self.ids, 0, [0, 0, -32])
        self.assertEqual(mask.sum(), 129)
        self.assertEqual(trace["root"], 2)
        np.testing.assert_array_equal(mask, (moved != self.xyz).any(1))
        np.testing.assert_allclose(
            pdist(self.xyz[mask]), pdist(moved[mask]), atol=1e-14
        )
        pivot = np.array(trace["spin"]["pivot"])
        np.testing.assert_allclose(
            np.linalg.norm(self.xyz[mask] - pivot, axis=1),
            np.linalg.norm(moved[mask] - pivot, axis=1),
        )

    def test_branch(self):
        xyz = np.zeros((6, 3))
        xyz[:, 0] = [0, 0.01, 0.12, 0.25, 0.35, -0.2]
        ids = np.array([0, 0, 1, 2, 3, 4])
        moved, mask, trace = articulate(xyz, ids, 1, [0, 0, 20], True)
        self.assertEqual(trace["selected"], [1, 2, 3])
        np.testing.assert_array_equal(mask, (moved != xyz).any(1))

    def test_render(self):
        img, trace = render_parts(
            self.model, BASE, True, ["0=16", "1=16"], 0, [0, 0, -32]
        )
        self.assertEqual(img.shape, (128, 384, 3))
        self.assertEqual(trace["selected_points"], 129)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            articulate(self.xyz, self.ids, None, [0, 0, 5])
        with self.assertRaises(ValueError):
            revise(self.model, BASE, True, ["0=64"])
        with self.assertRaises(ValueError):
            draw(np.zeros(1728), 10, 4)
