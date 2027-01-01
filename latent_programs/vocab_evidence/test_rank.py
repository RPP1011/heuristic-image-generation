"""Validate the exported scores and the partitions without requiring the image archive."""

import unittest

import cv2
import numpy as np

from .legacy import rank
from .features import unpad
from .source import FRAMES, OUT
from .train import read, splits


class TestRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read(OUT / "evaluation.json")

    def test_partition(self):
        fitting = set(self.report["training_ids"])
        test = {r["uid"] for r in self.report["test"]}
        audit = {r["uid"] for r in self.report["audit"]}
        ids = np.array(sorted(fitting | test | audit))
        self.assertEqual(len(ids), self.report["train_count"] + self.report["test_count"] + len(audit))
        train_mask, test_mask, expected = splits(ids)
        self.assertEqual(fitting, set(ids[train_mask]))
        self.assertEqual(test, set(ids[test_mask]))
        self.assertEqual(audit, set(expected))
        self.assertTrue(all(r["uid"] in fitting for r in read("vocab_photos/picks.json").values()))
        eligible = [r for r in self.report["test"] if r["tags"]]
        self.assertEqual(len(eligible), self.report["eligible"])
        for k in [1, 5]:
            hit = sum(bool(set(r["tags"]).intersection(r["top"][:k])) for r in eligible)
            self.assertEqual(hit, self.report["hits"]["model"][str(k)])

    def test_catalog(self):
        scores = rank(np.zeros((93, 120, 3), np.uint8))
        self.assertEqual(sorted(scores), self.report["names"])
        self.assertLessEqual(set(scores), set(read("../docs/vocabulary.json")["concepts"]))
        self.assertTrue(all(v >= 8 for v in self.report["counts"].values()))
        values = list(scores.values())
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values, sorted(values, reverse=True))

    def test_format(self):
        for image in [np.zeros((20, 20), np.uint8), np.zeros((10, 10, 3)), np.zeros((0, 20, 3), np.uint8)]:
            with self.assertRaises(ValueError):
                rank(image)
        source = np.full((30, 30, 3), [241, 237, 222], np.uint8)
        source[7:23] = 120
        np.testing.assert_array_equal(unpad(source), source[7:23])
        # Other border colors are retained.
        source[0, 0] = source[-1, -1] = 0
        np.testing.assert_array_equal(unpad(source), source)

    def test_export_on_local_frames(self):
        rows = self.report["test"][::13] + self.report["audit"]
        if not all((FRAMES / f"{r['uid']}-frame.rgb.png").exists() for r in rows):
            self.skipTest("Requires the original local COCO frame cache")
        for row in rows:
            bgr = cv2.imread(str(FRAMES / f"{row['uid']}-frame.rgb.png"))
            scores = rank(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            self.assertEqual(list(scores)[:5], row["top"], row["uid"])
            if "scores" in row:
                np.testing.assert_allclose(list(scores.values())[:5], row["scores"], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
