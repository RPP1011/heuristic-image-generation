import unittest

from regions.expanded import dictionary
from regions.lvis import fit


class ExpandedTests(unittest.TestCase):
    def test_ambiguity_including_missing_sense(self):
        index = {
            "support": {
                "bow_(decorative)": {"synonyms": ["ribbon"]},
                "bow_(weapon)": {"synonyms": []},
                "plate": {"synonyms": ["dish"]},
            },
            "classes": {"bow_(decorative)": [], "plate": []},
        }
        aliases, ambiguous = dictionary(index, {"dish": []})
        self.assertEqual(aliases["bow decorative"], "bow_(decorative)")
        self.assertEqual(aliases["ribbon"], "bow_(decorative)")
        self.assertNotIn("bow", aliases)
        self.assertEqual(len(ambiguous["bow"]), 2)
        self.assertNotIn("dish", aliases)
        self.assertNotIn("bow weapon", aliases)

    def test_shard_join_before_selection(self):
        ids = [1, 3, 4]
        coco = {
            i: {
                "file_name": f"{i}.jpg",
                "width": 80,
                "height": 80,
                "license": 4,
                "flickr_url": "example",
            }
            for i in ids
        }
        data = {
            "images": [
                {
                    "id": i,
                    "width": 80,
                    "height": 80,
                    "coco_url": f"https://example/train2017/{i}.jpg",
                }
                for i in ids
            ],
            "annotations": [
                {
                    "id": i,
                    "image_id": i,
                    "category_id": 1,
                    "area": 1600,
                    "bbox": [10, 10, 40, 40],
                    "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]],
                }
                for i in ids
            ],
            "categories": [
                {
                    "id": 1,
                    "name": "square",
                    "synset": "square",
                    "frequency": "c",
                    "synonyms": ["square"],
                }
            ],
        }
        index = fit(data, coco, {1, 3})
        self.assertEqual(index["support"]["square"]["photos"], 2)
        self.assertTrue(set(index["sources"]) <= {1, 3})
        self.assertEqual(fit(data, coco, {1})["classes"], {})
        data["images"][0]["width"] = 82
        with self.assertRaises(ValueError):
            fit(data, coco, {1, 3})


if __name__ == "__main__":
    unittest.main()
