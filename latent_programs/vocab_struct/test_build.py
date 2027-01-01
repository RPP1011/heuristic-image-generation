"""The extracted programs stand alone and preserve local edit semantics."""

import json
import unittest

import numpy as np

from tabby.patterns import pattern_for
from tabby.program import edited, signal, visibility

from .build import ROOT, entries, extract
from .inspect import PHOTOS, mounted


class TestSubjects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = entries()

    def test_closed_programs(self):
        seen = set()
        for name, row in self.records.items():
            with self.subTest(name=name):
                part = row["scene"]
                self.assertEqual(set(row), {"aliases", "source", "scene"})
                self.assertTrue(row["source"])
                self.assertIn(name.replace("_", " "), row["aliases"])
                self.assertTrue(seen.isdisjoint(row["aliases"]))
                seen.update(row["aliases"])
                json.dumps(part, allow_nan=False)
                groups = part["groups"]
                self.assertEqual(groups["world"], {"pivot": [128, 128]})
                for key in groups:
                    chain = set()
                    while key != "world":
                        self.assertNotIn(key, chain)
                        chain.add(key)
                        key = groups[key]["parent"]
                for surface in part["surfaces"].values():
                    self.assertNotIn("section", surface)
                    self.assertNotIn("shadow_from", surface)
                    self.assertIn(surface["parent"], groups)
                    pattern_for(part, surface)
                # Cover every ray with a single external background and check
                # the framed subject's silhouette stays away from all edges.
                p = mounted(part)
                ids = visibility(p, size=64)
                foreground = ids != len(p["surfaces"])
                self.assertGreater(foreground.sum(), 50)
                self.assertFalse(foreground[[0, -1]].any())
                self.assertFalse(foreground[:, [0, -1]].any())

    def test_panda_head_turn(self):
        p = mounted(self.records["red_panda"]["scene"])
        q = edited(p, {"groups/right_head/turn_deg": 18})
        ids = [i for i, s in enumerate(p["surfaces"].values(), 1) if s["parent"] == "right_head"]
        n = 92
        touched = np.isin(visibility(p, size=n), ids) | np.isin(visibility(q, size=n), ids)
        touched = touched.reshape(n, 2, n, 2).any((1, 3))
        changed = (signal(p, size=n) != signal(q, size=n)).any(2)
        self.assertGreater(changed.sum(), 100)
        self.assertFalse((changed & ~touched).any())

    def test_buoy_detached_from_dinghy(self):
        buoy = self.records["buoy"]["scene"]
        dinghy = self.records["dinghy"]["scene"]
        self.assertIn("float", buoy["groups"])
        self.assertNotIn("float", dinghy["groups"])
        self.assertTrue(set(buoy["surfaces"]).isdisjoint(dinghy["surfaces"]))
        self.assertFalse(any(k.startswith("gull") for k in dinghy["groups"]))

    def test_extract_isolation(self):
        source = self.records["zebra"]["scene"]
        clone = extract(source, "zebra")
        self.assertEqual(set(clone["patterns"]), {"coat"})
        self.assertGreater(sum(pattern_for(clone, s) is not None for s in clone["surfaces"].values()), 1)
        clone["patterns"]["coat"]["duty"] = 0.11
        clone["groups"]["zebra"]["pivot"][0] = 999
        self.assertNotEqual(clone["patterns"]["coat"], source["patterns"]["coat"])
        self.assertNotEqual(clone["groups"]["zebra"], source["groups"]["zebra"])

    def test_photo_ids(self):
        folio = json.loads((ROOT / "folio/sources.json").read_bytes())
        roster = json.loads((ROOT / "semantic_fit/roster.json").read_bytes())
        for name, uid in PHOTOS.items():
            src = self.records[name]["source"]
            if "folio/" in src:
                self.assertEqual(folio[src.split("/")[2]]["image"], uid)
            elif name in roster:
                self.assertIn(uid, roster[name])
            else:
                self.assertEqual((name, uid), ("zebra", 75778))


if __name__ == "__main__":
    unittest.main()
