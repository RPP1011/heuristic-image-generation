"""Check the supported runtime without loading historical image detectors."""

import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import vocab_evidence

from . import cli
from .release import release


class RuntimeTest(unittest.TestCase):
    def test_removed_commands_cannot_fall_back(self):
        for args in (
            ["encode", "photo.jpg", "out"],
            ["select", "photo.jpg", "out", "--rules"],
        ):
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["shared_vocab", *args]),
                patch.object(cli, "Library") as library,
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                cli.main()
            self.assertEqual(raised.exception.code, 2)
            library.assert_not_called()
        self.assertFalse(hasattr(vocab_evidence, "rank"))

    def test_standalone_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "runtime.zip"
            release(dest)
            with ZipFile(dest) as archive:
                self.assertNotIn(
                    "latent_programs/shared_vocab/observe.py", archive.namelist()
                )
                self.assertFalse(
                    any("/run/shared_vocab/" in f for f in archive.namelist())
                )
                archive.extractall(tmp)
            work = Path(tmp) / "latent_programs"
            for action, source, out in (
                ("plan", "two red pandas on a tree branch", "plan"),
                ("render", "plan/latent.json", "replay"),
            ):
                subprocess.run(
                    [sys.executable, "-B", "-m", "shared_vocab", action, source, out],
                    cwd=work,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            for name in ("latent.json", "scene.json", "tokens.json", "decoded.png"):
                self.assertEqual(
                    (work / "plan" / name).read_bytes(),
                    (work / "replay" / name).read_bytes(),
                )
