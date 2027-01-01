"""Paired measurements must track identity swaps and preserve empty scenes."""

import unittest

from .audit_iteration import assignments, compare, paired, summarize


class IterationAudit(unittest.TestCase):
    def test_swaps_and_unchanged_photos(self):
        start = assignments([{"box": 1, "mask": 1}, {"box": 2, "mask": 3}])
        self.assertEqual(start, [2, ["1"]])
        revisions = {
            7: {
                "initial": [start, start],
                "neighbors": [[3, ["1", "2"]], start],
                "verified": [[3, ["2"]], start],
            }
        }
        initial = {7: start, 8: [0, []]}
        rows = compare(initial, revisions, 0)
        result = summarize(rows, [7, 8])
        self.assertEqual(result["photos"], 2)
        self.assertEqual(result["total"], {"gains": [[7, "2"]], "losses": [[7, "1"]]})
        self.assertEqual(paired(result["total"], [7, 8])["tied"], 2)
        replay = summarize(compare(initial, revisions, 1), [7, 8])
        self.assertEqual(replay["total"], {"gains": [], "losses": []})

    def test_reject_stale_results(self):
        revisions = {
            7: {key: [[0, []]] for key in ["initial", "neighbors", "verified"]}
        }
        with self.assertRaisesRegex(ValueError, "outside"):
            compare({}, revisions, 0)
        with self.assertRaisesRegex(ValueError, "Stale"):
            compare({7: [1, ["1"]]}, revisions, 0)
