"""Synthetic textures only. No corpus or network needed."""

import json
import unittest

import numpy as np
from PIL import Image

from articulation.audit import connected
from articulation.kinematics import rotate
from articulation.model import RigModel, layer, world
from articulation.skin import deform
from articulation.test_transfer import _fixture


class TestRender(unittest.TestCase):
    def setUp(self):
        self.source = np.zeros((17, 3))
        self.source[[5, 7, 9]] = [[4.5, 6.5, 2], [12.5, 6.5, 2], [20.5, 6.5, 2]]
        self.owner = np.full((16, 24), -1)
        self.owner[2:14, 1:5] = 0
        self.owner[5:8, 5:13] = 7
        self.owner[5:8, 13:22] = 9
        arr = np.zeros((*self.owner.shape, 4), np.uint8)
        arr[self.owner >= 0] = [100, 50, 25, 255]
        arr[self.owner == 9] = [200, 80, 70, 255]
        self.im = Image.fromarray(arr)

    def test_identity(self):
        im, offset = deform(self.im, self.owner, self.source, self.source)
        self.assertEqual(im.tobytes(), self.im.tobytes())
        self.assertEqual(offset, (0, 0))

    def test_outside_crop(self):
        target = rotate(self.source, 5, -90)
        im, offset = deform(self.im, self.owner, self.source, target)
        self.assertLess(offset[1], 0)
        self.assertEqual(im.getpixel((4, -10 - offset[1])), (200, 80, 70, 255))
        self.assertEqual(im.getpixel((2, 12 - offset[1])), (100, 50, 25, 255))
        self.assertTrue(
            connected(np.asarray(im)[:, :, 3] >= 128, target[[5, 7, 9], :2] - offset)
        )

    def test_no_leak_from_background(self):
        target = rotate(self.source, 7, 37)
        result, _ = deform(self.im, self.owner, self.source, target)
        a = np.asarray(result)
        self.assertTrue(np.all(a[a[..., 3] > 0, 0] >= 100))
        with self.assertRaises(ValueError):
            deform(self.im, np.zeros_like(self.owner), self.source, target)

    def test_support(self):
        mask = np.zeros((10, 10), bool)
        mask[4, [1, 2, 8, 9]] = True
        self.assertFalse(connected(mask, [[1, 4], [9, 4]]))
        self.assertFalse(connected(mask, [[-5, 4]]))

    def test_program(self):
        model = RigModel.__new__(RigModel)
        source, donor = _fixture()
        model.actors = {
            k: {"image": i, "pose": (p / [100, 160, 1]).tolist(), "aspect": 0.625}
            for k, i, p in [("s", 1, source), ("d", 2, donor), ("excluded", 3, donor)]
        }
        model.bank = {
            "cactor-" + k: np.zeros((40, 25, 5), np.uint8) for k in model.actors
        }
        model.rules = {
            "act/obj": {"actors": ["s", "d", "excluded"], "objects": {}, "n": 1}
        }
        model.context = {
            "rules": {},
            "fallback": {"anchor": "box", "center": [0, 0], "n": 1, "scale": 0.1},
        }
        p = {
            "layers": [
                {
                    "annotation": "actor-s",
                    "slot": "actor",
                    "image": 1,
                    "center": [0.5, 0.5],
                    "size": [0.5, 0.8],
                },
                {
                    "annotation": 11,
                    "slot": "object",
                    "image": 3,
                    "label": "thing",
                    "size": [0.08, 0.08],
                    "center": [0.2, 0.2],
                },
            ]
        }
        before = json.dumps(p)
        q = model.turn(p, 5, 15)
        q = model.reach(q, 9, [85, 80])
        q = model.place(q, [0.4, 0.6])
        np.testing.assert_allclose(
            model.pose(json.loads(json.dumps(q)))[9, :2], [85, 80]
        )
        self.assertEqual(layer(q, "object")["center"], [0.4, 0.6])
        np.testing.assert_allclose(
            world(layer(q, "actor"), [50, 80], model.shape("s")), [0.5, 0.5]
        )
        result = model.change_action(p, "act")
        self.assertEqual(result["rig"]["operations"][0]["trace"]["target"], "d")
        self.assertEqual(layer(result, "actor"), layer(p, "actor"))
        self.assertEqual(json.dumps(p), before)
        with self.assertRaises(ValueError):
            model.place(p, [1, np.nan])
