"""Image-to-slot provenance, directional addressing and source-free replay."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from vocab_evidence.features import content_box

from .cli import save
from .grounding import bind_source, locate, read_source, source_map
from .library import Library
from .observe import frame
from .overlay import chart
from .structure import infer_structure


class NamesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Library()

    def test_measured_geometry_and_visibility(self):
        rgb = np.full((256, 256, 3), 70, "u1")
        rgb[39:93, 89:166] = 224
        rgb[154:] = 121
        visible = np.ones((256, 256), bool)
        visible[130:170, 91:108] = False
        trace = {}
        z = infer_structure(rgb, np.zeros(2), visible, trace)
        self.assertEqual(z, infer_structure(rgb, np.zeros(2), visible))
        self.assertEqual(len(z["panels"]), 1)
        box = trace["/structure/panels/0"]["box"]
        np.testing.assert_allclose(box, [89, 39, 166, 93], atol=2)
        self.assertNotEqual(box[2] - box[0], z["panels"][0]["size"][0])
        for a, _, b, _ in trace["/structure/split"]["bands"]:
            self.assertTrue(b <= 91 or a >= 108)
        self.assertEqual(len(trace["/structure/split"]["segments"]), 2)

    def test_source_follows_a_slot_when_positions_cross(self):
        im = np.full((160, 160, 3), [241, 237, 222], "u1")
        im[26:133] = 180
        crop = content_box(im)
        self.assertEqual(crop, [0, 26, 160, 133])
        img, offset = frame(im[26:133])
        self.assertEqual(offset.tolist(), [0, 42.5])
        trace = {
            "/structure/panels/0": {"method": "four edges", "box": [160, 57, 240, 114]},
            "/structure/panels/1": {"method": "four edges", "box": [48, 57, 128, 114]},
        }
        z = {
            "vocabulary": self.lib.version,
            "instances": [],
            "structure": {
                "panels": [
                    {"position": [200, 128], "size": [80, 56]},
                    {"position": [88, 128], "size": [80, 56]},
                ]
            },
        }
        source = source_map(im, crop, img, offset, trace, z)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            edited = Path(tmp) / "edited"
            save(base, self.lib, z, decisions={"source": source})
            original = locate(base / "latent.json", self.lib, "right panel")[
                "entities"
            ][0]
            self.assertEqual(original["evidence"]["box"], [100, 61.6667, 150, 97.3333])
            changed = self.lib.edit(
                z, "right panel", role="monitor_screen", move=[-160, 0]
            )
            save(edited, self.lib, changed, source=read_source(base / "latent.json", z))
            result = locate(edited / "latent.json", self.lib, "left monitor")
            item = result["entities"][0]
            self.assertEqual(item["id"], original["id"])
            self.assertEqual(item["evidence"], original["evidence"])
            self.assertEqual(item["source"], "assigned")
            self.assertNotIn("source", changed)
            photo = Path(tmp) / "im.png"
            Image.fromarray(im).save(photo)
            chart(result, photo)
            Image.fromarray(im[::-1]).save(photo)
            with self.assertRaisesRegex(ValueError, "Photo differs"):
                chart(result, photo)
            (edited / "latent.json").write_text(json.dumps(z))
            with self.assertRaisesRegex(ValueError, "different latent"):
                locate(edited / "latent.json", self.lib)

    def test_no_invented_measurements(self):
        z = {
            "vocabulary": self.lib.version,
            "instances": [],
            "structure": {"split": 128},
        }
        rows = self.lib.describe(z)["entities"]
        with self.assertRaisesRegex(ValueError, "differ"):
            bind_source({"measurements": {}}, z, rows)
        with tempfile.TemporaryDirectory() as tmp:
            save(tmp, self.lib, z)
            self.assertFalse((Path(tmp) / "source.json").exists())
            with self.assertRaisesRegex(ValueError, "image encoding"):
                locate(Path(tmp) / "latent.json", self.lib)

    def test_edited_repeat_retains_measured_segments(self):
        rgb = np.full((256, 256, 3), 66, "u1")
        for y in [81, 105, 129, 153]:
            rgb[y : y + 3, 44:212] = 200
        trace = {}
        s = infer_structure(rgb, np.zeros(2), np.ones((256, 256), bool), trace)
        z = {"vocabulary": self.lib.version, "structure": s, "instances": []}
        src = source_map(rgb, [0, 0, 256, 256], rgb, np.zeros(2), trace, z)
        changed = self.lib.edit(z, "repeat_1", count=5, role="shelves")
        after = bind_source(src, changed, self.lib.describe(changed)["entities"])
        item = next(e for e in after["entities"] if e["id"] == "repeat_1")
        self.assertEqual(len(item["roots"]), 5)
        self.assertEqual(len(item["evidence"]["segments"]), 4)
