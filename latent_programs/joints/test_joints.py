import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .data import DEV, FRESH, selected
from .draw import camera, transform
from .infer import pack, solve, unpack
from .observe import unproject, visibility


class JointTests(unittest.TestCase):
    def test_only_observed_inputs(self):
        self.assertFalse(selected("gt/trans.json", False))
        self.assertFalse(selected("end/train/rgba/0000.png", True))
        self.assertFalse(selected("start/train/rgba/0000.png", False))
        self.assertTrue(selected("start/train/rgba/0000.png", True))
        self.assertFalse(selected("end/test/rgba/0000.png", False))
        self.assertTrue(selected("end/train/depth/0011.png", False))
        self.assertFalse(selected("end/train/depth/0012.png", False))
        self.assertTrue(selected("end/test/rgba/0003.png", True))
        self.assertFalse(selected("end/test/rgba/0004.png", True))

    def test_round_trip(self):
        d = np.full((128, 128), 2200, dtype="uint16")
        p = np.eye(4)
        p[:3, :3] = Rotation.from_rotvec([0.5, 0.2, -0.4]).as_matrix()
        p[:3, 3] = [3, 4, 5]
        xyz, y, x = unproject(d, p, 180)
        cam = camera(p, 180, len(d))
        uv, z = cam.project(xyz)
        np.testing.assert_allclose(uv, np.stack([x, y], -1), atol=1e-6)
        np.testing.assert_allclose(z, 2.2)
        np.testing.assert_array_equal(visibility(xyz, [(p, 180, d)])[:, 1], 1)
        np.testing.assert_array_equal(visibility(xyz, [(p, 180, d + 100)])[:, 0], 1)

    def test_transform(self):
        r = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        center = np.array([1.0, 2.0, 3.0])
        code = pack(r, center - r @ center + np.array([0, 0, 1]))
        x = np.array([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]])
        mask = np.array([True, False])
        halfway = transform(x, mask, code, 0.5)
        np.testing.assert_allclose(halfway[0], [1 + 2**-0.5, 2 + 2**-0.5, 3.5])
        np.testing.assert_allclose(
            transform(halfway, mask, code, 0.5), [[1, 3, 4], [3, 3, 3]]
        )
        np.testing.assert_allclose(transform(x, mask, code, 0), x)
        np.testing.assert_allclose(transform(x, mask, code, -1)[0], [1, 1, 2])

    def test_slide(self):
        code = pack(np.eye(3), np.array([0.01, 0.2, -0.3]))
        self.assertEqual(code.nbytes, 12)
        np.testing.assert_allclose(
            transform(np.zeros((1, 3)), [True], code, 0.5), [[0.005, 0.1, -0.15]]
        )

    def test_registration(self):
        a = np.random.default_rng(13).normal(size=(140, 3)) * [0.3, 0.05, 0.01]
        r = Rotation.from_euler("y", 30, degrees=True).as_matrix()
        t = np.array([0.05, -0.12, 0.08])
        b = a @ r.T + t
        best = min(solve(a, b), key=lambda row: row[0])
        np.testing.assert_allclose(best[1], r, atol=1e-6)
        np.testing.assert_allclose(best[2], t, atol=1e-6)

    def test_artifacts(self):
        for name in DEV + FRESH:
            for n in (2, 4, 8, 12):
                with np.load(Path("run") / f"joint_{name}_{n}.npz") as f:
                    self.assertEqual(f["views"], n)
                    np.testing.assert_array_equal(
                        f["code"], f["candidates"][int(f["choice"])]
                    )
                    self.assertEqual(np.unpackbits(f["active"]).sum(), f["counts"][2])
                    r, _ = unpack(f["code"])
                    self.assertAlmostEqual(np.linalg.det(r), 1.0)
