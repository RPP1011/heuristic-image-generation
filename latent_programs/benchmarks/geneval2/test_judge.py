import unittest

from benchmarks.geneval2.judge import boundaries
from benchmarks.geneval2.report import breakdown


class Shards(unittest.TestCase):
    def test_contiguous_complete_and_ordered(self):
        for counts in ([3, 5, 7, 21, 10], [1, 100, 1, 1, 1], [1] * 30):
            rows = [{"vqa_list": [None] * n} for n in counts]
            for workers in range(1, len(rows) + 1):
                chunks = boundaries(rows, workers)
                self.assertEqual(len(chunks), workers)
                self.assertTrue(all(b > a for a, b in chunks))
                self.assertEqual(
                    [i for a, b in chunks for i in range(a, b)], list(range(len(rows)))
                )
        with self.assertRaises(ValueError):
            boundaries(rows, 0)

    def test_unsupported_images_stay_in_groups(self):
        rows = [
            {
                "program": {"layers": []},
                "n": 3,
                "qa": [["object", "test", "yes", 0.1]],
                "am": 10,
                "gm": 10,
            },
            {
                "program": {"layers": [{}]},
                "n": 3,
                "qa": [["object", "test", "yes", 0.8]],
                "am": 80,
                "gm": 80,
            },
        ]
        report = breakdown({}, rows)
        self.assertEqual(
            report["groups"]["3"], {"images": 2, "empty": 1, "am": 45, "gm": 45}
        )
        self.assertEqual(report["groups"]["empty"]["images"], 1)
        self.assertEqual(report["question_diagnostics"]["object"]["count"], 2)
