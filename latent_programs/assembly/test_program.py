"""Check quantization, observation limits, reproducibility and edit scope."""

import unittest

import numpy as np

from .observe import depth_shell, masks, signature
from .program import WEIGHTS, Vocabulary, pack, unpack
from .replay import apply, subtree
from .sample import equivalence, sample


class ProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS) as w:
            cls.model = Vocabulary(w, "learned")

    def test_pack(self):
        q = np.arange(32)
        self.assertEqual(len(pack(q)), 20)
        np.testing.assert_array_equal(unpack(pack(q)), q)
        for invalid in (q - 1, q + 1, q[:-1], q.astype(float)):
            with self.assertRaises(ValueError):
                pack(invalid)
        with self.assertRaises(ValueError):
            unpack(b"")

    def test_hidden_cell(self):
        points = np.indices((3, 3, 3)).reshape(3, -1).T / 8
        no_center = np.delete(points, 13, axis=0)
        self.assertEqual(depth_shell(points).sum(), 26)
        np.testing.assert_array_equal(depth_shell(points), depth_shell(no_center))
        np.testing.assert_array_equal(masks(points), masks(no_center))
        self.assertAlmostEqual(
            float(np.linalg.norm(signature(masks(points)))), 1, places=5
        )

    def test_field_locality(self):
        q = self.model.index[0].copy()
        before = self.model.decode(q)
        q[3] = (q[3] + 1) % 32
        changed = before != self.model.decode(q)
        self.assertTrue(changed.any())
        self.assertTrue((self.model.groups[changed] == 3).all())

    def test_paths(self):
        np.testing.assert_array_equal(
            np.flatnonzero(subtree(np.arange(32), "01")), np.arange(8, 16)
        )
        for bad in ("", "2", "000111"):
            with self.assertRaises(ValueError):
                subtree(np.arange(32), bad)

    def test_replay(self):
        q = unpack(bytes.fromhex("8341eeb01f970000f01d2b0002d0002501bfec17"))
        base, _ = apply(self.model, q, [], None)
        painted, trace = apply(self.model, q, [], "01")
        self.assertEqual(trace["selected_points"], 405)
        self.assertEqual(trace["changed_cells"], 0)
        self.assertEqual(trace["before"], trace["after"])
        self.assertTrue((base != painted).any())
        for update in ("32=0", "1=-1", "1=32", "1=0=3"):
            with self.assertRaises(ValueError):
                apply(self.model, q, [update], None)

    def test_sample_trace(self):
        def draw():
            return sample(self.model.index, "context", np.random.default_rng(123))

        q, trace = draw()
        self.assertEqual(draw()[1], trace)
        self.assertEqual(sorted(r[0] for r in trace["decisions"]), list(range(32)))
        for i, v, p, _ in trace["decisions"]:
            self.assertEqual(q[i], v)
            self.assertTrue(0 < p <= 1)
        same = equivalence(self.model)
        for bank, labels in zip(self.model.bank, same, strict=True):
            np.testing.assert_array_equal(
                labels[:, None] == labels, (bank[:, None] == bank).all(2)
            )


if __name__ == "__main__":
    unittest.main()
