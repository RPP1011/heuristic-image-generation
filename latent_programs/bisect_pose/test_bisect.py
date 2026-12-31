"""Reproducibility and intervention checks on the actual editable states."""

import json
import unittest
from itertools import product
from zipfile import ZipFile

import cv2
import numpy as np

from affinity.edits import png
from affinity.generate import translate
from claims import paint
from discovery.geometry import decode
from discovery.review import SET

from . import bands, color, inverse, motion, probe, scene, support, trace
from .scene import PRIMARY, ROOT, SEED


def read(p):
    return json.loads((ROOT / p).read_bytes())


def state(k):
    return read("states/" + k + ".json")


class TestBisect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_text(self):
        z = scene.planted(PRIMARY)
        self.assertEqual(z, state("1111"))
        self.assertEqual(paint.plan(scene.prompt(PRIMARY), SEED), state("0000"))
        uncolored = scene.uncolored(PRIMARY, SEED)
        for code in map("".join, product("01", repeat=4)):
            hybrid = scene.mixed(PRIMARY, uncolored, code)
            self.assertEqual(hybrid, state(code))
            self.assertEqual(png(decode(hybrid)), (ROOT / (code + ".png")).read_bytes())

    def test_programs(self):
        v = read("scores.json")["examples"]
        self.assertEqual(len(v), 83)
        with (
            ZipFile(ROOT / "renders.zip") as f,
            ZipFile(ROOT / "support.zip") as h,
            ZipFile(ROOT / "colors.zip") as g,
        ):
            for a in (f, h, g):
                self.assertIsNone(a.testzip())
            for w in motion.WORDS:
                name = f"{w}-{SEED}/"
                self.assertEqual(
                    f.read(name + "0000.png"), g.read(name + "paint-00.png")
                )
                self.assertEqual(f.read(name + "0000.png"), h.read(w + "/00.png"))
        self.assertEqual(set(read("support.json")), set(motion.WORDS))

    def test_color(self):
        d = read("color.json")
        self.assertEqual(len(d), len(motion.WORDS) * len(SET["seeds"]))
        for word in ["laptop", "frisbee"]:
            z = state(word + "-paint-00")
            base = scene.uncolored(word, SEED)
            alt, log = color.lift(word, base, z)
            self.assertEqual(log, d[f"{word}-{SEED}"]["assignment"])
            self.assertEqual(alt, state(word + "-lift"))
            self.assertNotEqual(z, alt)
            for g, b in zip(alt["groups"][1:], z["groups"][1:], strict=True):
                for p, q in zip(g["parts"], b["parts"], strict=True):
                    p["rgb"] = q["rgb"]
            self.assertEqual(z, alt)

    def test_inverse(self):
        z = state("1111")
        v = state("recovered")
        self.assertEqual(inverse.align(z, PRIMARY, "decoded"), v)
        self.assertEqual(inverse.exchange(z, v, "1111"), v)
        self.assertEqual(inverse.exchange(z, v, "0000"), z)
        self.assertEqual(inverse.exchange(z, v, "1110"), state("rebound"))
        self.assertEqual(inverse.exchange(z, v, "0001"), state("regroup"))
        self.assertEqual(inverse.overlap([1, 1, 2], [4, 4, 3]), 1.0)
        np.testing.assert_array_equal(decode(state("regroup")), decode(z))
        np.testing.assert_array_equal(decode(state("rebound")), decode(v))

    def test_nonidentifiability(self):
        z = state("1111")
        k = read("inverse.json")["anchor"]
        twin = inverse.split(z, k)
        self.assertNotEqual(twin, z)
        np.testing.assert_array_equal(decode(z), decode(twin))
        a, b = [translate(t, 1, k, *inverse.STEP) for t in (z, twin)]
        self.assertEqual(a, state("moved"))
        self.assertEqual(b, state("twin-moved"))
        diff = (decode(a) != decode(b)).any(2)
        self.assertGreater(diff.sum(), 0)
        self.assertEqual(diff.sum(), read("inverse.json")["twin"]["edited_different"])
        self.assertEqual(z["groups"][2], b["groups"][2])

    def test_motion(self):
        forecasts = read("predictions.json")
        result = read("motion.json")
        self.assertEqual(set(forecasts), set(motion.WORDS))
        self.assertEqual(result["summary"], motion.summary(result["rows"]))
        with ZipFile(ROOT / "motion.zip") as f:
            self.assertEqual(len(f.namelist()), 560)
            self.assertIsNone(f.testzip())
        for word in [PRIMARY, "snowboard"]:
            _, p = motion.predict(word)
            self.assertEqual(p, forecasts[word])
            self.assertEqual(
                motion.score((word, p), save=False)[1], result["rows"][word]
            )

    def test_swap(self):
        for w in support.CASES:
            base = scene.uncolored(w, SEED)
            for code in support.CODES:
                z = support.swap(w, base, code)
                self.assertEqual(z, state(w + "-" + code))
                for a, b in zip(z["groups"], base["groups"], strict=True):
                    for key in scene.PARENTS:
                        self.assertEqual(a[key], b[key])
            self.assertEqual(
                state(w + "-lower")["groups"][:2], state(w + "-00")["groups"][:2]
            )
            self.assertEqual(
                state(w + "-lower")["groups"][2], state(w + "-11")["groups"][2]
            )

    def test_weights(self):
        data = read("bands.json")["examples"]
        for w in support.CASES:
            self.assertEqual(bands.load(w, "00"), state(w + "-00"))
            a, b = [bands.load(w, code) for code in ("00", "02")]
            target = decode(b).astype("i2")
            area = probe.footprints(a)[1] | probe.footprints(b)[1]
            weights = np.array(data[w]["mean_weights"])
            np.testing.assert_allclose(weights.sum(-1), np.ones((2, 3)))
            with ZipFile(ROOT / (w + "-bands.zip")) as f:
                self.assertEqual(len(f.namelist()), 64)
                for key, row in data[w]["rows"].items():
                    z = json.loads(f.read(key + ".json"))
                    self.assertEqual(z["groups"][:2], a["groups"][:2])
                    if key == "00000":
                        self.assertEqual(z, a)
                    if key == "11111":
                        self.assertEqual(z, b)
                    x = cv2.imdecode(np.frombuffer(f.read(key + ".png"), np.uint8), 1)[
                        :, :, ::-1
                    ]
                    self.assertEqual(abs(x - target)[area].mean(), row["mae"])
                    if key in ("10000", "01111", "10110"):
                        np.testing.assert_array_equal(x, decode(z))
        with np.load(ROOT / "shapes.npz") as f:
            for key, d in read("shapes.json").items():
                masks = f[key] > 0
                self.assertEqual(d["balanced_iou"], trace.iou(*masks[3:]))
