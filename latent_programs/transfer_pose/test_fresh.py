"""Capture checks. Read image headers only for held-out targets."""

import importlib.util
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HAS_BULLET = importlib.util.find_spec("pybullet") is not None
if HAS_BULLET:
    from tree.capture import ARMS

    from .fresh import NAMES, QUERY_YAW, ROOT, SENSOR_YAW, trajectory


def schema(path):
    result = {}
    with ZipFile(path) as archive:
        for member in archive.namelist():
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version != (1, 0):
                    raise ValueError("unexpected array header")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                result[member.removesuffix(".npy")] = (shape, dtype)
    return result


@unittest.skipUnless(HAS_BULLET, "requires PyBullet capture environment")
class FreshTest(unittest.TestCase):
    def test_azimuths(self):
        previous = {(5 + 135 * i) % 360 for i in range(8)} | {26, 147, 264}
        self.assertFalse(previous.intersection(SENSOR_YAW + QUERY_YAW))
        self.assertEqual(len(set(SENSOR_YAW + QUERY_YAW)), 9)

    def test_actions(self):
        for name in NAMES:
            k = 3 if name in ARMS else 4
            q = trajectory(name, k)
            np.testing.assert_array_equal(trajectory(name, k), q)
            self.assertEqual(q.shape, (13, k))
            self.assertTrue(((q >= 0) & (q <= 1)).all())
            steps = np.diff(q, axis=0)
            self.assertTrue((np.abs(steps) >= 0.001).all())
            self.assertTrue((steps[1:10] * steps[:9] < 0).any(0).all())

    def test_cached_clips(self):
        previous = Path("cache/passive")
        if not (ROOT / "kuka_sensor.npz").exists() or not previous.exists():
            self.skipTest("needs complete passive and fresh clip caches")
        for name in NAMES:
            with self.subTest(name=name):
                for kind in ("sensor", "rgb", "eval"):
                    fn = f"{name}_{kind}.npz"
                    expected = schema(previous / fn)
                    if kind == "eval":
                        expected["query_z"] = ((9, 128, 128), np.dtype("uint16"))
                        expected["rest_to_frame"] = expected["transforms"]
                    self.assertEqual(schema(ROOT / fn), expected)
                with np.load(ROOT / f"{name}_sensor.npz") as sensor:
                    self.assertTrue(sensor["depth"].any(axis=(2, 3)).all())
                    poses = sensor["poses"]
                with np.load(previous / f"{name}_sensor.npz") as old:
                    self.assertFalse(
                        np.isclose(poses[:, None], old["poses"])
                        .all(axis=(-2, -1))
                        .any()
                    )
                with np.load(ROOT / f"{name}_eval.npz") as meta:
                    held = meta["cameras"].reshape(3, 3, 4, 4)
                    self.assertFalse(
                        np.isclose(poses[:, None], held[0]).all(axis=(-2, -1)).any()
                    )
                    for repeat in held[1:]:
                        np.testing.assert_array_equal(repeat, held[0])
                    relative = meta["rest_to_frame"]
                    np.testing.assert_allclose(
                        relative @ np.linalg.inv(relative[10]),
                        meta["transforms"],
                        atol=1e-10,
                    )
                    np.testing.assert_array_equal(
                        meta["actions"], trajectory(name, 3 if name in ARMS else 4)
                    )


if __name__ == "__main__":
    unittest.main()
