"""Synthetic checks for the local level set and the fused-component guard."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

if importlib.util.find_spec("trimesh") and importlib.util.find_spec("skimage"):
    from . import band, mesh
from .range_words import pack, unpack


@unittest.skipUnless("mesh" in globals(), "install assembly/mesh_requirements.txt")
class BandTest(unittest.TestCase):
    def setUp(self):
        x, y, z = np.indices((12,) * 3) - 5.5
        bell = np.exp(-0.5 * ((x / 3) ** 2 + (y / 2) ** 2 + (z / 1.5) ** 2))
        self.model = SimpleNamespace(bank=bell.reshape(1, -1).astype("f"))
        self.r = np.array([2, 1, 0, 11, 12, 7, 0])

    def test_tighter_closed_skin_with_original_level(self):
        before = mesh.field(self.model, self.r, 3)
        after = band.field(self.model, self.r, 3)
        self.assertEqual(after.shape, (30, 36, 24))
        self.assertTrue(np.all(after <= 2 * mesh.LEVEL))
        self.assertLess(np.count_nonzero(after > 0.2), np.count_nonzero(before > 0.2))
        surface = mesh.skin(after, self.r[:3], 3)
        self.assertTrue(surface.is_volume)
        self.assertEqual(surface.body_count, 1)

    def test_thin_part_retains_support(self):
        r = self.r.copy()
        r[4] = r[1] + 1
        np.testing.assert_allclose(
            mesh.field(self.model, r, 3), band.field(self.model, r, 3)
        )

    def test_constant_density_and_one_cell(self):
        uniform = SimpleNamespace(bank=np.ones((1, 12**3), dtype="f"))
        output = band.field(uniform, np.zeros(7, dtype=int), 3)
        self.assertEqual(output.shape, (3, 3, 3))
        np.testing.assert_allclose(output, 0.4)
        self.assertTrue(mesh.skin(output, np.zeros(3), 3).is_volume)

    def test_guard_does_not_add_bodies(self):
        records = np.stack([[0, i, 0, 6, i + 5, 5, 0] for i in (0, 5, 10, 15, 20)])
        raw = pack(records)
        r, _ = unpack(raw)
        baseline = mesh.fused_skin(r, (mesh.field(self.model, x, 3) for x in r), 3)
        candidate = band.fused(self.model, raw, 3)
        self.assertLessEqual(candidate.body_count, baseline.body_count)
        self.assertTrue(candidate.is_volume)


if __name__ == "__main__":
    unittest.main()
