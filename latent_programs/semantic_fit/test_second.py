"""Replay all saved examples and verify split membership and shape reuse."""

import json
import unittest

import numpy as np
from PIL import Image

from confluence.code import decode
from tabby.check import blocks, cells, ids
from tabby.program import compile_scene, edited, render, transform

from .encode import encode, finish
from .frames import reduce_jpeg
from .learn import load
from .recognize import frame, splits
from .shapes import expanded
from .sources import CACHE, HERE, ROSTER, RUN, load_skill

OUT = RUN / "v2"


def read(path):
    return json.loads(path.read_bytes())


class SecondPass(unittest.TestCase):
    def test_partitions(self):
        p = splits()
        labels = {k for row in p["labels"].values() for k in row}
        audits = {k for row in p["audit"].values() for k in row}
        self.assertEqual(len(labels), 161)
        self.assertEqual(len(audits), 18)
        self.assertEqual(audits, {int(k) for k in read(HERE / "audit_boxes.json")})
        self.assertEqual(audits, {r["uid"] for r in read(OUT / "audit.json")["cases"]})
        self.assertEqual(
            labels, {r["uid"] for r in read(OUT / "balance.json")["cases"]}
        )
        extra = {int(k) for k in read(HERE / "extent_boxes.json")}
        self.assertTrue(extra <= labels)
        self.assertEqual(extra, {r["uid"] for r in read(OUT / "extent.json")["cases"]})
        self.assertEqual(len(extra), 30)
        report = read(OUT / "evaluation.json")
        controls = read(OUT / "label_control.json")
        for row in report["cases"]:
            self.assertEqual(ROSTER[row["truth"]][row["fold"]], row["uid"])
            self.assertEqual(
                controls[str(row["uid"])]["with_labels"], row["image"]["guessed"]
            )
        for d, expected in [("predictions", 24), ("audit", 18)]:
            self.assertEqual(len(list((OUT / d).glob("*/decisions.json"))), expected)
            for path in (OUT / d).glob("*/decisions.json"):
                data = read(path)
                self.assertFalse(data["label_supplied"])
                self.assertEqual(
                    data["subject"], max(data["scores"], key=data["scores"].get)
                )

    def test_shared_weights(self):
        original = read(RUN / "model/layout.json")
        model = read(OUT / "model/layout.json")
        untied = expanded(model)
        maximum = 0.0
        for name, graph in original["graphs"].items():
            for s, t in zip(
                graph["surfaces"], untied["graphs"][name]["surfaces"], strict=True
            ):
                self.assertEqual(s["name"], t["name"])
                maximum = max(
                    maximum, abs(np.subtract(s["outline"], t["outline"])).max()
                )
        self.assertLessEqual(maximum, 0.00061)
        # Shared weights should reach different classes, one local map only its owner.
        uses = [
            (n, i)
            for n, g in model["graphs"].items()
            for i, s in enumerate(g["surfaces"])
            if s.get("shape") == 0
        ]
        self.assertGreater(len({n for n, i in uses}), 1)
        model["shapes"][0][0][0] += 0.5
        shared = expanded(model)
        for n, i in uses:
            self.assertNotEqual(
                shared["graphs"][n]["surfaces"][i], untied["graphs"][n]["surfaces"][i]
            )
        n, i = uses[0]
        model["graphs"][n]["surfaces"][i]["map"][4] += 0.25
        changed = expanded(model)
        delta = [
            (n, j)
            for n, g in changed["graphs"].items()
            for j, s in enumerate(g["surfaces"])
            if s != shared["graphs"][n]["surfaces"][j]
        ]
        self.assertEqual(delta, [(n, i)])

    def test_full_replay(self):
        for base in [RUN / "teachers", OUT / "predictions", OUT / "audit"]:
            for path in sorted(base.glob("*/scene.json")):
                with self.subTest(path=str(path)):
                    scene = read(path)
                    z = read(path.with_name("tokens.json"))
                    self.assertEqual(compile_scene(scene), z)
                    with Image.open(path.with_name("decoded.png")) as im:
                        np.testing.assert_array_equal(decode(z), np.asarray(im))

    def test_shorebird_turn(self):
        folder = OUT / "predictions/40971"
        p = read(folder / "scene.json")
        edit = edited(p, read(folder / "edit.patch.json"))
        change = (render(edit) != render(p)).any(2)
        mask = blocks(cells(ids(p, "head") | ids(edit, "head")))
        self.assertTrue(change.any())
        self.assertFalse(change[~mask].any())
        for key in ["eye", "bill"]:
            self.assertEqual(p["groups"][key]["parent"], "head")
            self.assertTrue(change[blocks(cells(ids(p, key) | ids(edit, key)))].any())
            self.assertFalse(
                np.allclose(transform(key, p["groups"]), transform(key, edit["groups"]))
            )
        for key in ["wing", "planted_leg", "raised_leg"]:
            np.testing.assert_array_equal(
                transform(key, p["groups"]), transform(key, edit["groups"])
            )

    @unittest.skipUnless(
        (CACHE / "v2-fold-0/weights.npz").exists() and (CACHE / "40971.jpg").exists(),
        "requires local training cache",
    )
    def test_prediction_replay(self):
        skill = load_skill()
        ref, b = skill.reference(CACHE / "40971.jpg")
        scene, decision = encode(*load(CACHE / "v2-fold-0"), ref, b)
        self.assertFalse(decision["label_supplied"])
        finish(scene, ref, skill)
        self.assertEqual(
            json.loads(skill.dump(scene)), read(OUT / "predictions/40971/scene.json")
        )

    @unittest.skipUnless(
        (CACHE / "40971.jpg").exists()
        and (CACHE.parent / "inverse_frames/40971-frame.rgb.png").exists(),
        "requires paired local cache",
    )
    def test_source_reduction(self):
        rgb, mask = reduce_jpeg((CACHE / "40971.jpg").read_bytes())
        cached, b = frame(40971)
        np.testing.assert_array_equal(rgb, cached)
        self.assertEqual(
            Image.fromarray(mask).getbbox(), tuple(round(v / 1.6) for v in b)
        )


if __name__ == "__main__":
    unittest.main()
