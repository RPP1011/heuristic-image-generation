import unittest

import numpy as np

from . import assembly_shape as assembly


class AssemblyTests(unittest.TestCase):
    def test_blank_and_tiny_frames_preserve_rows(self):
        rows = []
        for shape in ((90, 160), (10, 12)):
            self.assertIs(
                rows,
                assembly.refine(
                    rows, np.array(shape[::-1]), np.full(shape, 120, dtype=np.uint8)
                ),
            )

    def test_duplicate_scales_are_one_vote(self):
        same = np.array([[0.8, 40, 10, 35], [0.6, 42, 11, 42]])
        self.assertIsNone(assembly.windows(same, (95, 160)))
        pair = assembly.windows(np.vstack([same, [0.6, 61, 12, 35]]), (95, 160))
        self.assertEqual(len(pair), 2)
        self.assertAlmostEqual(pair[0, 5], 0.6)
        self.assertIsNone(
            assembly.windows(np.vstack([same, [0.6, 61, 51, 35]]), (95, 160))
        )

    def test_completed_neighbor_can_support_weaker_votes(self):
        measurements = np.zeros((2, 20))
        measurements[:, 1:5] = [[0.48, 40, 10, 35], [0.48, 58, 12, 35]]
        measurements[:, 8] = 1.5
        self.assertEqual(list(assembly.choose(measurements, (95, 160), [])), [])
        anchor = np.array([[12, 10], [24, 45]])
        self.assertEqual(
            len(list(assembly.choose(measurements, (95, 160), [anchor]))), 2
        )
        self.assertEqual(
            list(assembly.choose(measurements, (95, 160), [anchor + [0, 36]])), []
        )

    def test_pair_is_required_even_when_both_votes_are_high(self):
        measurements = np.zeros((2, 20))
        measurements[:, 1:5] = [[0.72, 40, 10, 35], [0.72, 58, 12, 35]]
        measurements[:, 8] = 4
        measurements[:, 12] = 1
        self.assertEqual(len(list(assembly.choose(measurements, (95, 160), []))), 2)
        measurements[1, 2] = 41
        self.assertEqual(list(assembly.choose(measurements, (95, 160), [])), [])

    def test_second_insert_checks_head_against_head(self):
        t = np.array([[0.2, 0.2], [0.27, 0.2], [0.27, 0.54], [0.2, 0.54]])
        h = np.array([[0.21, 0.16], [0.26, 0.16], [0.26, 0.20], [0.21, 0.20]])
        offers = [(3.0, [("person", t), ("person_head", h)], assembly.RULE, {})]
        size = np.array([160, 95])
        rows = assembly.insert([], size, offers, trace=True)
        self.assertEqual(rows[1][0]["parent"], 0)
        self.assertIs(assembly.insert(rows, size, offers), rows)


if __name__ == "__main__":
    unittest.main()
