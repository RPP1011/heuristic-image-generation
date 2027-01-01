"""Check the image-to-program boundary independently of the source archive."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from tabby.program import signal

from .batch import SIZE, encode, existing


class ImagePrograms(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((SIZE, SIZE))
        self.mask = (((x - 71) / 54) ** 2 + ((y - 80) / 36) ** 2 < 1).astype("uint8")
        self.rgb = np.zeros((SIZE, SIZE, 3), "uint8")
        self.rgb[self.mask > 0] = [24, 84, 211]
        self.rgb[(self.mask > 0) & (x > 70)] = [218, 139, 66]

    def test_repeatable_edit_without_source(self):
        scene = encode(self.rgb, self.mask)
        self.assertEqual(scene, encode(self.rgb, self.mask))
        self.assertIn("region_1", scene["groups"])
        replayed = json.loads(json.dumps(scene))
        self.rgb.fill(0)
        original = signal(replayed, size=SIZE)
        replayed["groups"]["subject"]["shift"] = [16, 0]
        shifted = signal(replayed, size=SIZE)
        np.testing.assert_allclose(shifted[:, 10:], original[:, :-10], atol=1)
        self.assertGreater(abs(original - shifted).mean(), 1)
        self.assertEqual(replayed["groups"]["region_1"]["parent"], "subject")

    def test_resume_rejects_incomplete_triple(self):
        with TemporaryDirectory() as temp:
            stem = Path(temp) / "demo"
            scene = encode(self.rgb, self.mask)
            self.assertIsNone(existing(stem))
            cv.imwrite(str(stem) + ".rgb.png", self.rgb)
            cv.imwrite(str(stem) + ".mask.png", self.mask * 255)
            stem.with_suffix(".json").write_text("{")
            self.assertIsNone(existing(stem))
            stem.with_suffix(".json").write_text(json.dumps(scene))
            self.assertEqual(existing(stem)[2], self.mask.sum())


if __name__ == "__main__":
    unittest.main()
