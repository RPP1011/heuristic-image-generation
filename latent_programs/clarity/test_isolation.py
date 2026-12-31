"""Synthetic COCO-style fixtures for isolation ranking."""

import json
import unittest

from clarity.isolation import score

IMAGE = {"width": 400, "height": 300}


def rect(key=1, x=100, y=100, w=100, h=100, category=2):
    return {
        "id": key,
        "category_id": category,
        "bbox": [x, y, w, h],
        "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]],
        "area": w * h,
    }


class IsolationTests(unittest.TestCase):
    def ranked(self, a, *others):
        value, info = score(a, IMAGE, [a.copy(), *others])
        json.dumps([value, info], allow_nan=False)
        self.assertIsInstance(info["clipped"], bool)
        self.assertIsInstance(info["pieces"], int)
        self.assertTrue(0 <= info["overlap"] <= 1)
        return value, info

    def test_rejections(self):
        for a in [
            {},
            rect(w=20),
            rect(w=25, h=30),
            rect(x=-10),
            dict(rect(), iscrowd=1),
            dict(rect(), area=float("nan")),
            dict(rect(), segmentation={"counts": []}),
            dict(rect(), segmentation=[]),
            dict(rect(), segmentation=[[1, 2, 3, 4, 5, 6]]),
        ]:
            with self.subTest(a=a):
                self.assertEqual(self.ranked(a)[0], 0)

    def test_frame_clearance(self):
        clipped, info = self.ranked(rect(x=0))
        self.assertTrue(info["clipped"])
        near, info = self.ranked(rect(x=5))
        self.assertFalse(info["clipped"])
        self.assertLess(clipped, near)
        self.assertLess(near, self.ranked(rect())[0])

    def test_overlap_is_union(self):
        clean, info = self.ranked(rect())
        self.assertEqual(info["overlap"], 0)
        crowded, info = self.ranked(rect(), rect(2, x=50), rect(3, x=125, w=50))
        self.assertEqual(info["overlap"], 0.75)
        self.assertLess(crowded, clean)

    def test_nearby_peer(self):
        peer, info = self.ranked(rect(), rect(2, x=205))
        self.assertEqual(info["overlap"], 0)
        self.assertLess(peer, self.ranked(rect(), rect(2, x=280))[0])
        self.assertLess(peer, self.ranked(rect(), rect(2, x=205, category=3))[0])

    def test_fragmentation_and_low_fill(self):
        parts = [rect(w=45), rect(x=155, w=45)]
        split = dict(
            rect(), area=9000, segmentation=[p["segmentation"][0] for p in parts]
        )
        fragmented, info = self.ranked(split)
        self.assertEqual(info["pieces"], 2)
        self.assertLess(fragmented, self.ranked(rect())[0])
        thin = dict(
            rect(),
            area=1450,
            segmentation=[[100, 100, 110, 100, 200, 195, 200, 200, 190, 200, 100, 105]],
        )
        value, info = self.ranked(thin)
        self.assertGreater(value, info["base"])
        self.assertGreater(self.ranked(rect(w=21, h=160))[0], 0)
