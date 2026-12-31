"""Round-trip the actual GLB scene graph and fused OBJ triangle surface."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .local import FILE, Local

try:
    import trimesh

    from .mesh import DEFAULT, build, save
except ModuleNotFoundError as exc:
    if exc.name not in {"trimesh", "skimage"}:
        raise
    trimesh = None


@unittest.skipUnless(trimesh, "install assembly/mesh_requirements.txt")
class MeshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FILE) as w:
            cls.model = Local(w)
        cls.raw = bytes.fromhex(DEFAULT)

    def test_edit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trace = save(self.model, self.raw, root / "table", piece=0)
            save(self.model, self.raw, root / "turned", piece=0, spin=[0, 0, -32])
            mesh = trimesh.load_mesh(root / "table.obj", process=False)
            self.assertTrue(mesh.is_volume)
            self.assertEqual(mesh.body_count, 1)
            self.assertEqual(len(mesh.faces), trace["fused"]["faces"])
            a, b = [
                trimesh.load_scene(root / f"{k}.glb", process=False)
                for k in ("table", "turned")
            ]
            self.assertEqual(len(a.geometry), 5)
            changed = []
            for part in trace["parts"]:
                name = part["name"]
                x, m = a.graph[name]
                y, n = b.graph[name]
                self.assertTrue(a.geometry[m].is_volume)
                np.testing.assert_array_equal(
                    a.geometry[m].vertices, b.geometry[n].vertices
                )
                np.testing.assert_array_equal(a.geometry[m].faces, b.geometry[n].faces)
                np.testing.assert_allclose(x[:3, 3], y[:3, 3])
                if not np.array_equal(x, y):
                    changed.append(name)
            self.assertEqual(changed, ["part_0_shape_16"])

    def test_heldout(self):
        _, mesh, trace = build(
            self.model, bytes.fromhex("151f2695f61c29d79ca4d07a4a8049c5a13b0b67")
        )
        self.assertTrue(mesh.is_volume)
        self.assertEqual(trace["fused"]["components"], 2)
        self.assertGreater(mesh.area, 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            build(self.model, self.raw, 3)
        with self.assertRaises(ValueError):
            build(self.model, b"")
