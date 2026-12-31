"""Validate logical byte offsets and retention during cache compaction."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import fetch
from .narratives import BLOCK, compact, line_at, source
from .observations import read_at


class TestNarratives(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ln1.jsonl"
            first = b'{"id":1}\n'
            tail = b'{"id":2}\n'
            data = first * (BLOCK // len(first) + 40) + tail
            expected = hashlib.sha256(data).hexdigest()
            path.write_bytes(data)
            compact(path, expected)
            self.assertEqual(path.read_bytes(), data)
            compact(path, expected, replace=True)
            self.assertFalse(path.exists())
            self.assertEqual(fetch.digest(path), expected)
            pos = len(data) - len(tail)
            with (
                patch.object(fetch, "ROOT", Path(d)),
                patch("knowledge.observations.ROOT", Path(d)),
            ):
                self.assertEqual(fetch.get(path.name, None), path)
                self.assertEqual(next(fetch.records(path.name)), {"id": 1})
                self.assertEqual(read_at(f"{path.name}:{pos}:0:4"), ({"id": 2}, 4))
            for p in [0, 9, BLOCK - 3, BLOCK, pos]:
                self.assertEqual(line_at(path, p), data[p : data.index(b"\n", p) + 1])
            path.with_suffix(".jsonl.offsets").unlink()
            self.assertEqual(line_at(path, pos), tail)
            with source(path) as f:
                self.assertEqual(f.read(), data)

    def test_preserve(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ln0.jsonl"
            data = b"test" * BLOCK
            path.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            with self.assertRaises(ValueError):
                compact(path, "wrong", replace=True)
            self.assertEqual(path.read_bytes(), data)
            compact(path, expected)
            path.with_suffix(".jsonl.offsets").write_text(json.dumps([0, 1, 2, 3]))
            with self.assertRaises((ValueError, EOFError, OSError)):
                compact(path, expected, replace=True)
            self.assertEqual(path.read_bytes(), data)
