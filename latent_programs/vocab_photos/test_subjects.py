"""Offline checks. These use only reduced programs, split manifests and Tabby."""

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from tabby.program import edited, signal, visibility
from vocab_posters.proof import frame

from .build import entries


class PhotoPrograms(unittest.TestCase):
    def test_sources(self):
        data = entries()
        picks = json.loads(Path(__file__).with_name("picks.json").read_bytes())
        self.assertEqual(set(data), set(picks))
        pool = json.loads(Path("semantic_fit/pool.json").read_bytes())
        sections = [
            *pool.values(),
            json.loads(Path("semantic_fit/roster.json").read_bytes()),
        ]
        excluded = {uid for words in sections for ids in words.values() for uid in ids}
        self.assertTrue(excluded.isdisjoint(v["uid"] for v in picks.values()))
        for name, choice in picks.items():
            item = data[name]
            self.assertEqual(item["aliases"], choice["aliases"])
            self.assertIn(
                f"image {choice['uid']}, annotation {choice['ann']},", item["source"]
            )

    def test_all_regions(self):
        for key, item in entries().items():
            with self.subTest(key=key):
                p = item["scene"]
                self.assertEqual(p["groups"]["world"], {"pivot": [128, 128]})
                self.assertEqual(p["groups"]["subject"]["parent"], "world")
                for obj in p["surfaces"].values():
                    parent = obj["parent"]
                    if parent != "subject":
                        self.assertEqual(p["groups"][parent]["parent"], "subject")
                    self.assertEqual(
                        set(obj), {"parent", "depth", "tilt", "outline", "tone"}
                    )
                    self.assertEqual(set(obj["tone"]), {"base", "across", "down"})
                    self.assertGreater(
                        cv2.contourArea(np.array(obj["outline"], "f").reshape(-1, 2)), 0
                    )
                q = frame(p)
                old = visibility(q)
                self.assertEqual(len(np.unique(old)), len(q["surfaces"]))
                q = edited(
                    q, {"groups/subject/shift": [8 / q["groups"]["world"]["scale"], 0]}
                )
                np.testing.assert_array_equal(visibility(q), np.roll(old, 16, axis=1))

    def test_local_light_edit(self):
        p = frame(entries()["donut"]["scene"])
        layer = "region_1"
        sid = list(p["surfaces"]).index(layer) + 1
        affected = (visibility(p, size=128) == sid).reshape(128, 2, 128, 2).any((1, 3))
        q = edited(p, {f"surfaces/{layer}/tone/base": [55, 240, 25]})
        changed = (signal(p, size=128) != signal(q, size=128)).any(axis=2)
        self.assertTrue(changed.any())
        self.assertFalse((changed & ~affected).any())


if __name__ == "__main__":
    unittest.main()
