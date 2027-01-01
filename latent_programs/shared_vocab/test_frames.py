"""Selection depends on coherent boundaries and real renderer bindings."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from tabby.program import signal, transform, visibility

from .cli import save
from .frames import detect, outline_encoding
from .grounding import locate
from .library import Library
from .overlay import chart
from .pixel import trace_pixel
from .residual import evidence_mask


class FrameTests(unittest.TestCase):
    def test_perspective_across_material_changes(self):
        y, x = np.indices((300, 400))
        gradient = np.uint8(40 + x * 0.23 + y * 0.14)
        self.assertFalse(detect(np.repeat(gradient[:, :, None], 3, 2)))
        corners = np.array([[38, 54], [262, 72], [257, 219], [45, 224]])
        for color in (120, 230):
            g = np.full((300, 400, 3), 60, "u1")
            cv2.fillConvexPoly(g, corners, [color] * 3)
            cv2.rectangle(g, (83, 91), (175, 156), [20] * 3, -1)
            result = detect(g)
            self.assertEqual(len(result), 1)
            np.testing.assert_allclose(result[0][0], corners, atol=2)

    def test_attachments_occlusion_and_pixel(self):
        lib = Library()
        rgb = np.zeros((256, 256, 3), "u1")
        guide = {
            "inputs": [sha256(rgb.tobytes()).hexdigest()],
            "size": [256, 256],
            "pieces": [
                {
                    "form": "frame",
                    "role": "laptop",
                    "outline": [20, 20, 150, 20, 150, 130, 20, 130],
                },
                {
                    "form": "panel",
                    "role": "laptop_screen",
                    "parent": 0,
                    "outline": [30, 30, 139, 30, 138, 115, 30, 115],
                },
                {
                    "form": "detail",
                    "role": "screen_detail",
                    "parent": 1,
                    "outline": [35, 55, 62, 55, 68, 100, 35, 100],
                },
                {
                    "form": "panel",
                    "role": "picture_frame",
                    "outline": [157, 30, 227, 30, 227, 116, 157, 116],
                },
            ],
        }
        z, src = outline_encoding(rgb, lib.version, guide)
        with self.assertRaisesRegex(ValueError, "different photo"):
            outline_encoding(255 - rgb, lib.version, guide)
        masks = [evidence_mask(src["size"], m) for m in src["measurements"].values()]
        self.assertEqual(np.sum(masks, axis=0).max(), 1)
        self.assertTrue(masks[2][71, 46])
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            save(p, lib, z, source=src)
            photo = p / "photo.png"
            Image.fromarray(rgb).save(photo)
            group = locate(p / "latent.json", lib, "laptop")
            self.assertEqual(len(group["entities"]), 3)
            chart(group, photo)
            self.assertEqual(
                len(locate(p / "latent.json", lib, "laptop screen")["entities"]), 2
            )
        report = lib.describe(z)
        scene = report["scene"]
        moved = lib.expand(lib.edit(z, "laptop", move=[8, 4]))
        for i in range(4):
            np.testing.assert_allclose(
                transform(f"environment.{i}", moved["groups"])[:, 2],
                [8, 4, 1] if i < 3 else [0, 0, 1],
            )
        ids = visibility(scene).reshape(256, 2, 256, 2)
        y, x = np.where(((ids == 3).sum((1, 3)) == 2) & ((ids == 4).sum((1, 3)) == 2))
        x, y = int(x[0]), int(y[0])
        t = trace_pixel(report, x, y)
        self.assertEqual(len(t["samples"]), 4)
        self.assertEqual(len({a["owner"] for a in t["samples"]}), 2)
        self.assertTrue(
            all(a["controls"][-1]["entity"] == "laptop" for a in t["samples"])
        )
        np.testing.assert_allclose(
            sum(np.array(a["rgb"]) * a["weight"] for a in t["samples"]), t["direct_rgb"]
        )
        np.testing.assert_array_equal(signal(scene)[y, x], t["direct_rgb"])
        c = t["codec"]
        np.testing.assert_array_equal(
            np.rint(np.clip(np.array(c["base_rgb"]) + c["detail"], 0, 255)),
            t["decoded_rgb"],
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            trace_pixel(report, -1, 2)
        z["structure"]["pieces"][0]["parent"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid structural"):
            lib.expand(z)
