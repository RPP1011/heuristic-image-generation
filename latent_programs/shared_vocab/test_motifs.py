"""Check novelty, masking, independent votes and source-free motif replay."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from tabby.program import signal

from .catalog import compact
from .library import Library
from .mining import aligned, discover, grid_feature, lattices, runs, variants
from .motifs import BANK, attach, extend
from .residual import reverse_map
from .residual_study import hide


def source(rgb, box=None):
    h, w = rgb.shape[:2]
    return {
        "content_box": [0, 0, w, h],
        "size": [w, h],
        "scene_viewport": [0, 0, 256, 256],
        "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
        "measurements": {"/structure/panels/0": {"box": box}} if box else {},
    }


def example(side=112):
    y, x = np.mgrid[:side, :side]
    a = np.where((x % 13 < 7) ^ (y % 13 < 7), 236, 18)
    return np.repeat(a[:, :, None], 3, 2).astype("u1")


class MotifTests(unittest.TestCase):
    def test_occlusion(self):
        a = example()
        hidden = hide(a.shape)
        b = a.copy()
        b[hidden] = 255 - a[hidden]
        x = lattices(a, source(a), hidden=hidden)
        self.assertTrue(x)
        self.assertEqual(x, lattices(b, source(b), hidden=hidden))
        np.testing.assert_array_equal(
            grid_feature(a, x[0], hidden), grid_feature(b, x[0], hidden)
        )

    def test_reserved_pixels_and_lookahead(self):
        a = example()
        a[:] = a[0]
        b = a.copy()
        b[:, 60:] = 24

        def query(rgb):
            return [
                r
                for r in runs(rgb, source(rgb), forecast=True)
                if r[1] == 0 and r[2] + r[4] * 4 <= 60
            ]

        self.assertTrue(query(a))
        self.assertEqual(query(a), query(b))
        self.assertFalse(list(runs(a, source(a, [0, 0, 112, 112]))))
        self.assertFalse(lattices(example(), source(example(), [0, 0, 112, 112])))

    def test_identities_and_phase(self):
        x = grid_feature(example(), (0.9, 0, 0, 0, 13))
        for grid in (False, True):
            for j, a in enumerate(variants(x, grid)):
                np.testing.assert_array_equal(x, aligned(a, j, grid))
        self.assertEqual(discover([(1, None, x)] * 10, grid=True), [])
        learned = discover([(i, None, x) for i in range(6)], grid=True)
        self.assertEqual(learned[0]["support"], 6)

    def test_catalog_edit_and_replay(self):
        base = Library()
        bank = json.loads(BANK.read_bytes())
        data = extend(base.data, bank)
        self.assertNotEqual(base.version, data["version"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(compact(data))
            lib = Library(path)
            z = lib.plan("two dotted grids")["latent"]
            self.assertEqual(len(z["instances"]), 2)
            # A hand-authored latent bypasses planning and RGB matching.
            manual = {
                "vocabulary": lib.version,
                "instances": [
                    {"concept": "dotted_grid", "position": [64, 128], "size": 88}
                ],
                "structure": {},
            }
            before = signal(lib.expand(manual))
            after = signal(lib.expand(lib.edit(manual, "dotted grid", move=[124, 0])))
            self.assertFalse(np.array_equal(before, after))
            np.testing.assert_array_equal(before[:, 16:112], after[:, 140:236])
            for row in bank:
                manual["instances"][0]["concept"] = row["name"]
                scene = lib.expand(manual)
                self.assertGreater(len(scene["surfaces"]), 1)
            rgb = example(260)
            src = source(rgb, [0, 0, 130, 260])
            z = {"vocabulary": lib.version, "instances": [], "structure": {}}
            # A high periodicity score alone cannot force a match. This true
            # checkerboard has no corresponding shape in the frozen bank.
            self.assertEqual(attach(rgb, z, src, lib.concepts), 0)
            rgb[:] = rgb[0]
            src = source(rgb, [0, 0, 130, 260])
            prior = reverse_map(src)
            self.assertGreater(attach(rgb, z, src, lib.concepts), 0)
            for k, e in src["measurements"].items():
                if k.startswith("/instances/"):
                    l, t, r, b = e["box"]
                    self.assertTrue(prior[t:b, l:r].all())
            self.assertNotIn("polygons", compact(z))
            self.assertTrue(lib.expand(z)["surfaces"])
