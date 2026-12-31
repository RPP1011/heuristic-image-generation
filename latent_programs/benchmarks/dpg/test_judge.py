"""Small synthetic files and stubbed downloads. No inference or network."""

import hashlib
import io
import json
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from benchmarks.dpg import judge
from benchmarks.dpg.check_runtime import check_versions


class JudgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        files = {"vocab.txt": (3, hashlib.sha256(b"abc").hexdigest())}
        pins = patch.object(judge, "FILES", files)
        pins.start()
        self.addCleanup(pins.stop)

    def test_validate_before_publication(self):
        folder = self.root / "checkpoint"
        for body in [b"ab", b"abcd", b"abd"]:
            with patch.object(judge, "urlopen", return_value=io.BytesIO(body)):
                with self.assertRaises(ValueError):
                    judge.checkpoint(folder, fetch=True)
                self.assertEqual(list(folder.iterdir()), [])
        with patch.object(judge, "urlopen", return_value=io.BytesIO(b"abc")) as get:
            judge.checkpoint(folder, fetch=True)
            judge.checkpoint(folder, fetch=True)
            judge.checkpoint(folder)
            get.assert_called_once()
            self.assertIn(judge.REVISION, get.call_args.args[0])
        (folder / "extra").touch()
        with self.assertRaises(ValueError):
            judge.checkpoint(folder)

    def test_corruption_is_never_overwritten(self):
        (self.root / "vocab.txt").write_bytes(b"bad")
        with patch.object(judge, "urlopen") as get:
            with self.assertRaises(ValueError):
                judge.checkpoint(self.root, fetch=True)
            get.assert_not_called()

    def test_grid_integrity(self):
        image = Image.new("RGB", (2, 2), (5, 1, 7))
        image.save(self.root / "a.png")
        records = {"a": hashlib.sha256(image.tobytes()).hexdigest()}
        with patch.object(judge, "SIDE", 1):
            judge.grids(self.root, ["a"], records)
            with self.assertRaises(ValueError):
                judge.grids(self.root, ["a"], {"a": "wrong"})
            with self.assertRaises(ValueError):
                judge.grids(self.root, ["a", "b"], records)

    def test_pin_checks(self):
        def version(name):
            if name == "lost":
                raise metadata.PackageNotFoundError(name)
            return "1.0"

        check_versions("# test\n--only-binary=demo\ndemo==1.0", version)
        with self.assertRaises(RuntimeError) as error:
            check_versions("demo==2.0\nlost==1.0", version)
        self.assertIn("absent", str(error.exception))
        self.assertIn("found 1.0", str(error.exception))

    def test_smoke_fails_closed_on_skipped_grid(self):
        # A zero exit status from ELLA does not establish that a grid scored.
        r = self.root
        (r / "images").mkdir()
        img = Image.new("RGB", (2, 2))
        img.save(r / "images/x.png")
        data = json.dumps(
            {"id": "x", "rgb_sha256": hashlib.sha256(img.tobytes()).hexdigest()}
        ).encode()
        (r / "programs.jsonl").write_bytes(data)
        (r / "manifest.json").write_text(
            json.dumps({"log_sha256": hashlib.sha256(data).hexdigest()})
        )
        (r / "dpg_bench").mkdir()
        (r / "dpg_bench/dpg_bench.csv").write_text(
            "item_id,proposition_id,dependency,question_natural_language\n"
            "bad,1,0,Skipped?\nx,1,0,Question?\n"
        )

        def stub(command, **kwargs):
            self.assertEqual(command[command.index("--pic-num") + 1], "4")
            self.assertEqual(kwargs["cwd"], r)
            print(
                f"load checkpoint from {judge.MODEL}/pytorch_model.bin",
                file=kwargs["stdout"],
            )
            print("<All keys matched successfully>", file=kwargs["stdout"])
            (r / "smoke/results.txt").write_text("DPG-Bench score: nan\n")
            (r / "smoke/results_detail.txt").touch()

        with (
            patch.object(judge, "ROOT", r),
            patch.object(judge, "__file__", str(r / "judge.py")),
            patch.object(judge, "SIDE", 1),
            patch.object(judge, "inputs", return_value={"x": "test"}),
            patch.object(judge.subprocess, "run", side_effect=stub),
            self.assertRaisesRegex(ValueError, "Incomplete answer coverage"),
        ):
            judge.run(Path("fake-python"), smoke=True)
        self.assertFalse((r / "smoke/audit.json").exists())

    def test_reject_partial_loading(self):
        with self.assertRaises(ValueError):
            judge.validate_keys("_IncompatibleKeys(missing_keys=['x'])")
        judge.validate_keys((Path(__file__).parent / "smoke/judge.txt").read_text())

    def test_committed_grid_log(self):
        folder = Path(__file__).parent
        manifest = json.loads((folder / "manifest.json").read_bytes())
        data = (folder / "programs.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), manifest["log_sha256"])


if __name__ == "__main__":
    unittest.main()
