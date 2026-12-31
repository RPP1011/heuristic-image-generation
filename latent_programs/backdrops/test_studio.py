"""Build and replay an independent generator bundle with no archives or split."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from discovery.geometry import decode

from . import bundle, guided, studio


class TestStudio(unittest.TestCase):
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for prompts, seed in [
                ([], 0),
                (["airplane"], -1),
                (["bridge"], 2**32),
                (["cat moving slowly toward a boat"], 23),
                (["boat unknown bridge"], 42),
            ]:
                with self.assertRaises(ValueError):
                    studio.render(prompts, seed, folder)
            self.assertFalse((folder / "scenes.html").exists())

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "studio.zip"
            bundle.write(path)
            with ZipFile(path) as arc:
                self.assertIsNone(arc.testzip())
                self.assertFalse(
                    any(
                        name.endswith((".png", ".jpg", ".zip", "challenge.json"))
                        for name in arc.namelist()
                    )
                )
                arc.extractall(root)

            def run(module, *args):
                subprocess.run(
                    [sys.executable, "-m", "backdrops." + module, *args],
                    cwd=root,
                    check=True,
                    capture_output=True,
                )

            args = ["bridge right of zebra", "--seed", "91742"]
            run("studio", *args)
            doc = (root / "studio/scenes.html").read_text()
            self.assertIn(args[0], doc)
            self.assertNotIn("520 frozen", doc)
            self.assertNotIn("Frozen prompt", doc)
            run("guided", *args)
            np.testing.assert_array_equal(
                np.array(Image.open(root / "drawing/image.png")),
                decode(guided.plan(args[0], 91742)),
            )


if __name__ == "__main__":
    unittest.main()
