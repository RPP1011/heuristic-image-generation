"""Check the quantized field, the contact rule, and multi-view pose replay."""

import unittest

import numpy as np
from scipy.ndimage import label

from .distance_fit import SCALE, regress, target
from .local import FILE, Local
from .range_words import unpack

try:
    from . import mesh
    from .distance import Distances, surface
    from .distance_eval import candidate, draw
    from .level_sets import repair
except ModuleNotFoundError as exc:
    if exc.name not in {"trimesh", "skimage"}:
        raise
    mesh = None


class TrainingTest(unittest.TestCase):
    def test_translation_permutation(self):
        xyz = np.array([[0, 1, 1], [0, 4, 2], [1, 3, 6]])
        w, x = target(xyz, [2, 0, 1])
        v, y = target((xyz + 4)[:, [2, 0, 1]], [0, 1, 2])
        np.testing.assert_array_equal(w, v)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(x.shape, (12**3,))
        self.assertGreater(x.max(), 0)
        self.assertLess(x.min(), 0)

    def test_slopes(self):
        x = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]])
        _, result = regress(x, np.array([[0.0, 0.2], [0.1, 0.2], [0.6, 0.2]]))
        self.assertEqual(result.dtype, np.int8)
        np.testing.assert_array_equal(
            result[0], np.rint(SCALE * np.array([0.7 / 3, 0.2]))
        )
        self.assertTrue(result[1, 0] > 0)
        self.assertTrue((result[1:, 1] == 0).all())


@unittest.skipUnless(mesh, "install assembly/mesh_requirements.txt")
class MarginsTest(unittest.TestCase):
    def test_fill(self):
        dense = -np.ones((12, 12, 12))
        dense[2:6, 2:6, 2:6] = 0.3
        dense[3:5, 3:5, 3:5] = -1
        result, level = surface(dense, -0.15)
        self.assertEqual(level, -0.15)
        self.assertTrue((result[2:6, 2:6, 2:6] > 0.2).all())
        self.assertTrue((result != 0.2).all())
        empty, lower = surface(dense - 3, -0.15)
        self.assertLess(lower, -0.15)
        self.assertTrue((empty > 0.2).any())

    def test_repair(self):
        r = np.array([[0, 0, 0, 4, 1, 1, 0]])
        x = np.full((15, 6, 6), -0.9)
        x[:5] = x[10:] = 0.1
        unchanged, t = repair(r, [x], 3)
        self.assertEqual(t["added"], 0)
        self.assertEqual(label(unchanged[0] > 0.2)[1], 2)
        x[5:10, 2:4, 2:4] = -0.3
        grids, t = repair(r, [x], 3)
        self.assertEqual(label(grids[0] > 0.2)[1], 1)
        self.assertGreater(t["added"], 0)
        self.assertTrue((grids[0][5:10, 0, 0] < 0.2).all())

    def test_density_control(self):
        r = np.array([[0, 0, 0, 4, 1, 1, 0]])
        x = np.full((15, 6, 6), 0.01)
        x[:5] = x[10:] = 1
        x[5:10, 2:4, 2:4] = 0.31
        grids, trace = repair(r, [x], 3, density=True)
        self.assertEqual(label(grids[0] > 0.2)[1], 1)
        self.assertEqual(trace["options"][0], [0.5, 2])
        self.assertTrue(np.all(grids[0][5:10, 0, 0] < 0.2))

    def test_replay_matches_measurement(self):
        raw = bytes.fromhex(mesh.DEFAULT)
        with np.load(FILE) as w:
            model = Local(w)
        d = Distances()
        self.assertEqual(int(d.support.sum()), 10240)
        _, parts, info = candidate(model, d, unpack(raw)[0], "repair")
        images = draw(parts, 0b11011, 0.125)[0]
        scene, fused, trace = mesh.build(
            model, raw, sub=3, method="repair", mask="11011", shift=[4, 0, 0]
        )
        self.assertIsNone(fused)
        self.assertEqual(info, trace["field_trace"])
        self.assertEqual(trace["structure"]["selected"], [0, 1, 3, 4])
        np.testing.assert_array_equal(np.hstack(images), mesh.pictures(scene, trace))
        with self.assertRaises(ValueError):
            mesh.build(model, raw, mask="001", method="repair")

    def test_normalized_widths(self):
        model = Distances()
        r = np.array([1, 3, 8, 3, 21, 10, 16])
        constant, c = model.predict(r, 3, mode="constant")
        self.assertEqual(constant.shape, (9, 57, 9))
        self.assertEqual(c["delta"], [0.0, 0.0, 0.0])
        self.assertEqual(c["id"], 16)
        _, g = model.predict(r, 3, mode="global")
        self.assertEqual(g["id"], 64)
