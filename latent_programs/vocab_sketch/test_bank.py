"""Verify deployment bytes without requiring training data or network access."""

import hashlib
import json
import unittest

from posebank.install import install, records

from .fetch import OUT, WORDS


class AppendTest(unittest.TestCase):
    def test_append_only(self):
        base = install()
        data = (OUT / "bank.bin").read_bytes()
        stats = json.loads((OUT / "storage.json").read_bytes())
        self.assertEqual(hashlib.sha256(data).hexdigest(), stats["sha256"])
        self.assertEqual(data[:5] + data[6 : len(base)], base[:5] + base[6:])
        self.assertEqual(data[5], base[5] + len(WORDS))
        extra = list(records(data))[base[5] :]
        names = [row[1 : 1 + row[0]].decode() for _, row in extra]
        self.assertEqual(names, WORDS)
        self.assertEqual(len(data) - len(base), sum(stats["added_costs"].values()))
        self.assertEqual(len(data) - len(base), sum(stats["record_bytes"].values()))

    def test_fitting_sources(self):
        stats = json.loads((OUT / "storage.json").read_bytes())
        self.assertEqual(list(stats["trace"]), WORDS)
        for trace in stats["trace"].values():
            for sources in trace["fit_sources"]:
                self.assertLessEqual(set(sources), set(range(48)))
                self.assertGreaterEqual(len(set(sources)), 3)
                self.assertEqual(sources[0], trace["anchor"])


if __name__ == "__main__":
    unittest.main()
