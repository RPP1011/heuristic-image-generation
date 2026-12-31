import unittest

import numpy as np

from .forecast import CONTEXTS, NAMES, options, select, switches, update
from .geometry import GRID, assisted, project
from .pilot import pairs


class TestForecast(unittest.TestCase):
    def test_tiny_update(self):
        x = np.zeros((4, 128, 128, 3), np.uint8)
        acc = np.zeros((np.prod(CONTEXTS), len(NAMES) + 1))
        update(acc, x)
        self.assertEqual(acc[:, 0].sum(), 1024)
        np.testing.assert_array_equal(switches(acc), NAMES.index("robust"))
        acc[5, -1] = 33
        self.assertEqual(switches(acc)[5], 0)
        state, fields, _ = options(x[:3])
        np.testing.assert_array_equal(select(switches(acc), state, fields), 0)
        with self.assertRaises(ValueError):
            options(x)

    def test_pinhole(self):
        # Plane z=-10, horizontal camera motion of one world unit.
        f = 140
        d = 10 * np.sqrt(1 + np.sum(((GRID.astype(float) - 63.5) / f) ** 2, -1))
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        q = np.array([[1.0, 0.0, 0.0, 0.0]] * 2)
        delta = project(d, f, p[0], np.eye(3), p[1], np.eye(3))
        np.testing.assert_allclose(delta[..., 0], -14, atol=1e-6)
        np.testing.assert_allclose(delta[..., 1], 0, atol=1e-6)
        a, b = assisted(d, f, p, q, {"flow": delta, "valid": np.ones_like(d, bool)})
        np.testing.assert_allclose(a, delta, atol=1e-6)
        np.testing.assert_allclose(b, delta, atol=1e-6)

    def test_pairs(self):
        seg = np.indices((32, 32))[1] < 16
        rgb = np.zeros((128, 128, 3), np.uint8)
        flow = np.stack((seg, seg), -1).astype(float)
        result = pairs(rgb, seg, seg, {"flow": flow, "camera": 0 * flow})
        self.assertEqual(result.shape, (64, 4))
        np.testing.assert_array_equal(result[:, 0], 0.5)
        np.testing.assert_array_equal(result[:, 1:3], 1)

    def test_rigid_and_support(self):
        from .support import rigid, supports

        xy = np.array([[0, 0], [3, 0], [0, 4]], float)
        self.assertIsNone(supports(np.array([[0, 0], [1, 1], [2, 2]])))
        self.assertEqual(len(set(supports(xy))), 3)
        x = np.column_stack([xy, [1, 3, 2]])
        r = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        t = np.array([1.0, 3.0, -2.0])
        a, b = rigid(x, x @ r + t)
        np.testing.assert_allclose(a, r, atol=1e-8)
        np.testing.assert_allclose(b, t, atol=1e-8)

    def test_dis_velocity(self):
        from .match import match

        x = np.random.default_rng(192).integers(256, size=(128, 128, 3), dtype=np.uint8)
        obs = match(np.stack([np.roll(x, i, axis=1) for i in range(3)]))
        for k in ["dis", "dis_cell"]:
            np.testing.assert_allclose(
                np.median(obs[k][6:-6, 6:-6], axis=(0, 1)), [1, 0], atol=0.15
            )

    def test_edit(self):
        from .edit import apply_edit, quantize

        code = np.full((32, 32, 5), 7, np.uint8)
        delta = quantize(np.full((32, 32, 2), 4.01))
        edited, trace = apply_edit(code, delta, (1, 1))
        self.assertEqual(delta.nbytes, 2048)
        self.assertEqual(trace["to"], [2, 2])
        np.testing.assert_array_equal(edited[2, 2], [15, 0, 7, 7, 7])
        edited[2, 2, :3] = trace["before"]
        np.testing.assert_array_equal(edited, code)
        unchanged, trace = apply_edit(code, delta, (31, 0))
        np.testing.assert_array_equal(unchanged, code)
        self.assertIsNone(trace["to"])

    def test_published_table(self):
        with np.load("run/motion_policy.npz") as artifact:
            for size in (1, 3, 10):
                key = f"n{size}"
                self.assertEqual(artifact[key][:, 0].sum(), 6144 * size)
                np.testing.assert_array_equal(
                    switches(artifact[key]), artifact[key + "_table"]
                )
