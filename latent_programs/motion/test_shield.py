"""Camera and calibration invariants for the soft renderer and ROC calculation."""

import unittest

import numpy as np

from . import locked, shield
from .program import Scene
from .shield_report import rank
from .test_locked import camera, cloud_at


class ShieldTest(unittest.TestCase):
    def setUp(self):
        self.args = (np.array([0, 0, 2], "f"), 2.0, [camera()] * 8, camera())
        self.cloud = cloud_at(range(90, 166))

    def test_unity_exact_and_bad_gain(self):
        a, b = locked.draw(self.cloud, *self.args, [[17, 18]])
        c, d = locked.draw(
            self.cloud, *self.args, [[17, 18]], gain=np.ones(len(self.cloud))
        )
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        for g in (
            [-1],
            np.zeros(len(self.cloud)),
            np.full(len(self.cloud), -1),
            np.full(len(self.cloud), np.nan),
        ):
            with self.assertRaises(ValueError):
                locked.draw(self.cloud, *self.args, [], gain=g)

    def test_partial(self):
        codes = cloud_at([128, 128, 128, 128])
        base, (off, on) = locked.draw(codes, *self.args, [[0], [1]], gain=[0, 1, 1, 1])
        np.testing.assert_array_equal(base, off)
        self.assertTrue((base != on).any())

    def test_mass_and_selection(self):
        cloud = self.cloud
        factors, info = shield.gains(cloud, *self.args)
        keep, _, _, w, _ = locked._prepare(cloud, *self.args)
        for m in shield.METHODS[1:]:
            self.assertAlmostEqual(float(w @ factors[m][keep]), info["mass"], places=4)
        scene = Scene(cloud)
        cmd = {"path": "!808080/64", "direction": "7f7f"}
        _, _, d = shield.draw(scene, *self.args, [cmd])
        self.assertEqual(d["decisions"][0]["ids"], scene.select(cmd["path"]).tolist())
        self.assertEqual(len(d["decisions"][0]["gain"]), 64)

    def test_boundary(self):
        y = np.array([True, False, True, False])
        ties = rank(y, np.zeros(4))
        self.assertAlmostEqual(ties["reject93"], 0.07)
        self.assertEqual(ties["auc"], 0.5)
        perfect = rank(y, y.astype(float))
        self.assertEqual(perfect, {"auc": 1.0, "reject93": 1.0})
        self.assertEqual(rank(y[:1], np.ones(1)), {})
        d = rank(y, np.array([1.0, 1.0, 2.0, 0.0]))
        self.assertAlmostEqual(d["reject93"], 0.57)
