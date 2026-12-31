"""Deterministic, offline checks of ancestry, probe choice and replay."""

import unittest

import numpy as np

from .evaluate import mark, point_target
from .fit import cloud, fingerprint, forest
from .probe import alternative
from .program import edit, levels
from .replay import orbit
from .rgb import predict
from .viewer import _order


def sample():
    raw = np.array([[True, True, False], [False, True, False], [False, False, True]])
    parent, masks, overlap = forest(raw)
    return {
        "parent": parent,
        "points": np.array([[1, 0, 0], [2, 0, 0], [4, 0, 0]]),
        "codes": np.array(
            [[0, 0, 900, 0, 0, 0], [0, 0, 0, 1000, 0, 0], [0, 0, 0, 0, 0, 500]],
            np.int16,
        ),
        "raw": raw,
        "masks": masks,
        "overlap": overlap,
    }


class TreeTests(unittest.TestCase):
    def test_order(self):
        m = sample()
        self.assertEqual(m["parent"].tolist(), [-1, 0, -1])
        self.assertEqual(_order(m["parent"].tolist()), [1, 0, 2])
        self.assertEqual(levels(m["parent"]).tolist(), [0, 1, 0])

    def test_order_matters(self):
        m = sample()
        y = edit(m, [1, 1, 0])
        np.testing.assert_allclose(y, [[0, 1, 0], [0, 3, 0], [4, 0, 0]], atol=1e-9)
        for method in ("add", "reverse", "exclusive"):
            self.assertGreater(np.linalg.norm(edit(m, [1, 1, 0], method) - y), 1)

    def test_nested_repair(self):
        raw = np.arange(12)[None, :] < np.array([[9], [7], [4]])
        raw[0, 0] = False
        raw[1, 0] = False
        p, m, _ = forest(raw)
        self.assertEqual(p.tolist(), [-1, 0, 1])
        self.assertTrue(m[:, 0].all())
        self.assertFalse(raw[0, 0])

    def test_equal_and_empty_unresolved(self):
        p, m, _ = forest(np.array([[1, 1], [1, 1], [0, 0]], bool))
        self.assertEqual(p.tolist(), [-1, -1, -1])
        self.assertFalse(m[-1].any())

    def test_alternate(self):
        m = sample()
        action, alt = alternative(m)
        self.assertEqual(alt["parent"].tolist(), [1, -1, -1])
        self.assertEqual(action.tolist(), [1, 1, 0])
        self.assertEqual(m["parent"].tolist(), [-1, 0, -1])
        np.testing.assert_array_equal(m["codes"], alt["codes"])

    def test_cycles(self):
        with self.assertRaises(ValueError):
            levels(np.array([1, 0]))
        with self.assertRaises(ValueError):
            _order([1, 0])

    def test_rgb(self):
        frames = np.zeros((3, 1, 10, 10, 3), np.uint8)
        frames[:, :, 2:8, 2:8] = 80
        frames[1, :, 3:7, 3:7] = 0
        frames[2, :, 4:6, 4:6] = 0
        for mode in ["departure", "change"]:
            self.assertEqual(predict(frames, mode).tolist(), [-1, 0])

    def test_projection(self):
        depth = np.zeros((1, 10, 10), np.uint16)
        depth[0, 4, 5] = 1000
        p, idx = cloud(depth, np.eye(4)[None], 8)
        np.testing.assert_allclose(p, [[0, 0, -1]])
        self.assertEqual(idx.ravel().tolist(), [0, 4, 5])
        self.assertNotEqual(fingerprint(p), fingerprint(p + 0.001))

    def test_static_and_tint(self):
        m = sample()
        np.testing.assert_allclose(edit(m, [0] * 3), m["points"], atol=1e-10)
        tr = np.stack([np.eye(4), np.eye(4)])
        tr[1, 0, 3] = 1
        np.testing.assert_allclose(
            point_target(m["points"], np.array([0, 1, 0]), tr), edit(m, [0, 1, 0])
        )
        original = np.zeros((3, 3), np.uint8)
        result = mark((original,), m["masks"][1])[0]
        self.assertEqual(result[:, 0].tolist(), [0, 124, 0])
        self.assertFalse(original.any())

    def test_camera_centers(self):
        midpoint = np.array([1.0, 2.0, 3.0])
        for yaw in (0, 45, 140, 350):
            xy, z = orbit(midpoint, 1.0, yaw).project(midpoint[None, :])
            np.testing.assert_allclose(xy, [[63.5, 63.5]])
            self.assertGreater(z[0], 0.0)

    def test_bad_request(self):
        with self.assertRaises(ValueError):
            edit(sample(), [1, 0])
        with self.assertRaises(ValueError):
            edit(sample(), [1, 0, 0], "invalid")
