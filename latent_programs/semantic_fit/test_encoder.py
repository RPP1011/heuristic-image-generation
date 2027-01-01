import json
import unittest

import numpy as np
from PIL import Image

from tabby.check import blocks, cells, ids
from tabby.program import edited, render

from .attachment import direct_boxes
from .encode import encode, finish
from .features import predict, train_forest
from .learn import load, proper_parts
from .sources import CACHE, ROSTER, RUN, load_skill


class Encoder(unittest.TestCase):
    def test_split_and_complete_records(self):
        rows = json.loads((RUN / "evaluation.json").read_bytes())["cases"]
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({r["uid"] for r in rows}), 24)
        for r in rows:
            uid = r["uid"]
            self.assertEqual(uid, ROSTER[r["truth"]][r["fold"]])
            self.assertNotIn(
                uid,
                [
                    k
                    for row in ROSTER.values()
                    for i, k in enumerate(row)
                    if i != r["fold"]
                ],
            )
            for side in ["teachers", "predictions"]:
                folder = RUN / side / str(uid)
                s = json.loads((folder / "scene.json").read_bytes())
                self.assertTrue(set(s) <= {"units", "groups", "surfaces"})
                self.assertTrue((folder / "decoded.png").is_file())
            self.assertTrue(
                json.loads((RUN / "teachers" / str(uid) / "report.json").read_bytes())[
                    "edit_changed_pixels"
                ]
                > 0
            )

    def test_exported_forest(self):
        x = np.arange(20, dtype=np.float32).reshape(-1, 1)
        y = (x[:, 0] > 9).astype(int)
        forest = train_forest(x, y, None, 8, 5)
        proba = predict(forest, x)
        np.testing.assert_allclose(proba.sum(1), 1)
        np.testing.assert_array_equal(proba.argmax(1), y)

    def test_anonymous_boxes_ignore_parentage(self):
        p = json.loads((RUN / "teachers/40971/scene.json").read_bytes())
        keys = set(proper_parts(p, "bird"))
        a = direct_boxes(p, keys)
        for node in p["groups"].values():
            node.clear()
        b = direct_boxes(p, keys)
        for k, v in a.items():
            np.testing.assert_array_equal(v, b[k])

    def test_frozen_edit(self):
        folder = RUN / "predictions/40971"
        p = json.loads((folder / "scene.json").read_bytes())
        q = edited(p, json.loads((folder / "edit.patch.json").read_bytes()))
        self.assertEqual(p["groups"]["bill"]["parent"], "head")
        self.assertEqual(p["groups"]["eye"]["parent"], "head")
        a = render(p)
        np.testing.assert_array_equal(a, np.asarray(Image.open(folder / "decoded.png")))
        diff = (render(q) != a).any(2)
        self.assertTrue(diff.any())
        self.assertFalse(diff[~blocks(cells(ids(p, "head") | ids(q, "head")))].any())

    @unittest.skipUnless((CACHE / "40971.jpg").exists(), "requires the study JPEG")
    def test_full_encoder_replay(self):
        skill = load_skill()
        image, bounds = skill.reference(CACHE / "40971.jpg")
        model, weights = load(RUN / "model")
        p, report = encode(model, weights, image, bounds)
        self.assertFalse(report["label_supplied"])
        self.assertEqual(report["subject"], "bird")
        finish(p, image, skill)
        decoded = render(json.loads(json.dumps(p)))
        self.assertEqual(decoded.shape, (256, 256, 3))


if __name__ == "__main__":
    unittest.main()
