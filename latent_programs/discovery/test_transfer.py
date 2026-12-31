import hashlib
import json
import zipfile
from unittest import TestCase

import numpy as np

from assemblies.relations import describe, dictionary

from .consensus import interpolate as consensus
from .corpus import OUT
from .drift import interpolate
from .review import tasks
from .tracker import DATES


class Transfer(TestCase):
    def test_hidden_ring(self):
        r = np.random.default_rng(54)
        a, b = r.integers(0, 32, (2, 24, 32, 32, 3), dtype=np.uint8)
        b[:, 14:18, 14:18] = a[:, 14:18, 14:18]
        ix = np.arange(len(a))
        x, y = [
            describe(field, ix, np.full((len(a), 2), 16), dictionary())
            for field in (a, b)
        ]
        np.testing.assert_array_equal(x[:, 1:], y[:, 1:])
        self.assertTrue((x[:, 0] != y[:, 0]).any())

    def test_withheld_views(self):
        p = np.array([[31.0, 35.0], [80.0, 78.0]])
        frames = {
            i: np.zeros((128, 128, 3), np.uint8) for i in range(24) if i not in DATES
        }
        for method in [interpolate, consensus]:
            data = dict(method(frames, p))
            self.assertEqual(tuple(data), DATES)
            for row in data.values():
                np.testing.assert_allclose(row["inter_combined"], p)

    def test_challenge_integrity(self):
        keys = json.loads((OUT / "key.json").read_text())
        cases = tasks()
        with zipfile.ZipFile(OUT / "images.zip") as f:
            self.assertEqual(set(f.namelist()), {k + ".png" for k in cases})
            for k, (kind, terms, seed) in cases.items():
                self.assertEqual(keys[k]["group"], kind)
                self.assertEqual(keys[k]["terms"], terms)
                self.assertEqual(keys[k]["seed"], seed)
                self.assertEqual(
                    hashlib.sha256(f.read(k + ".png")).hexdigest(), keys[k]["sha256"]
                )
        first, second = [
            json.loads((q / "temporal.json").read_text()) for q in (OUT, OUT / "second")
        ]
        self.assertFalse(set(first["all_ids"]) & set(second["all_ids"]))
        for report in (first, second):
            self.assertGreaterEqual(report["returns"]["clips"], 30)
