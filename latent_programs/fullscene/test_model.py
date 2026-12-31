import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fullscene.contours import stats
from fullscene.model import Generator
from fullscene.study import swap_shape


class SceneTests(unittest.TestCase):
    def test_every_draw_without_source_banks(self):
        # Load and execute the new sampler with only four numerical/lexical files.
        records = Path("run/fullscene_draws.jsonl").read_text().splitlines()
        base = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "run").mkdir()
            for path in (
                "book.npy",
                "fullscene.npz",
                "fullscene_terms.json",
                "relation_rules.npz",
            ):
                (Path(tmp) / "run" / path).symlink_to(base / "run" / path)
            try:
                os.chdir(tmp)
                model = Generator()
                for line in records:
                    r = json.loads(line)
                    program = r["pooled"]
                    image = model.render(program)
                    # Resampling kernels can differ across Pillow versions.
                    again, plan = model.generate(r["prompt"], r["seed"])
                    np.testing.assert_array_equal(image, again)
                    self.assertEqual(len(plan["layers"]), len(program["layers"]))
                    if Image.__version__ == "13.0.0" and np.__version__ == "2.3.5":
                        self.assertEqual(
                            hashlib.sha256(image.tobytes()).hexdigest(),
                            r["rgb_sha256"]["Pooled"],
                        )
            finally:
                os.chdir(base)

    def test_mask_and_surface_independence(self):
        m = Generator()
        p = m.compile("A blue vase beside a red vase", 0)
        a, b = p["layers"]
        self.assertLess(a["center"][0], b["center"][0])
        first = m.patch(a)
        a["surface_seed"] += 1
        second = m.patch(a)
        np.testing.assert_array_equal(first.getchannel("A"), second.getchannel("A"))
        self.assertNotEqual(first.tobytes(), second.tobytes())
        self.assertEqual(
            swap_shape(first, m.patch(b)).getchannel("A").tobytes(),
            first.getchannel("A").tobytes(),
        )
        self.assertEqual(
            p["scene"], m.compile("A blue vase beside a red vase", 0)["scene"]
        )

    def test_contours(self):
        compact = np.ones((96, 96), np.uint8)
        legs = compact.copy()
        legs[40:, :] = 0
        legs[40:, ::6] = 1
        x, y = stats(compact), stats(legs)
        self.assertAlmostEqual(x[0], 4)
        self.assertGreater(y[0], x[0])
        self.assertGreater(y[1], x[1])
