"""Synthetic oracle checks against exhaustive disjoint node selection."""

import itertools
import unittest

import numpy as np

from branches.budget import optimal, optimal_many


def _brute(children, target, k):
    n = target.size
    nodes = [1 << i for i in range(n)]
    for left, right in children:
        nodes.append(nodes[left] | nodes[right])
    truth = sum(1 << i for i in np.flatnonzero(target).tolist())
    errors = [truth.bit_count()] * (k + 1)
    for count in range(1, k + 1):
        for group in itertools.combinations(nodes, count):
            union = 0
            for part in group:
                if union & part:
                    break
                union |= part
            else:
                errors[count] = min(errors[count], (truth ^ union).bit_count())
        errors[count] = min(errors[count], errors[count - 1])
    return nodes, truth, errors[1:]


class BudgetTests(unittest.TestCase):
    def test_against_brute_force(self):
        # Deliberately interleave row-major leaves and merge order.
        trees = [
            [[4, 0], [3, 2], [1, 5], [7, 6], [9, 8]],
            [[4, 0], [6, 2], [3, 7], [5, 8], [1, 9]],
        ]
        masks = np.array(list(itertools.product([False, True], repeat=6))).reshape(
            -1, 2, 3
        )
        for tree in trees:
            batch = optimal_many(tree, masks)
            for mask, answers in zip(masks, batch, strict=True):
                self.assertEqual(answers, optimal(tree, mask))
                nodes, truth, expected = _brute(tree, mask, 4)
                self.assertEqual(len(answers), 4)
                for budget, chosen in enumerate(answers, 1):
                    self.assertLessEqual(len(chosen), budget)
                    union = 0
                    for node in chosen:
                        self.assertIs(type(node), int)
                        self.assertFalse(union & nodes[node])
                        union |= nodes[node]
                    self.assertEqual((truth ^ union).bit_count(), expected[budget - 1])

    def test_empty_and_complete(self):
        children = np.array([[0, 1], [2, 3], [4, 5]])
        self.assertEqual(optimal(children, np.zeros((2, 2), bool)), [[], [], [], []])
        self.assertEqual(optimal(children, np.ones((2, 2), bool)), [[6]] * 4)
        self.assertEqual(optimal(children, np.ones((2, 2), bool), k=0), [])
        single = np.empty((0, 2), dtype=int)
        self.assertEqual(optimal(single, [[True]]), [[0]] * 4)

    def test_deep_tree(self):
        n = 1024
        children = [[0, 1]] + [[n + i - 2, i] for i in range(2, n)]
        mask = np.zeros((32, 32), bool)
        mask.flat[[0, 1, 2, 800, 1000]] = True
        self.assertEqual(optimal(children, mask)[-1], [n + 1, 800, 1000])

    def test_invalid(self):
        for tree in [[[0, 1], [1, 3]], [[0, 3], [1, 2]], [[0, 1], [-1, 3]], [[0, 1]]]:
            with self.assertRaises(ValueError):
                optimal(tree, [[True, False, True]])
        with self.assertRaises(ValueError):
            optimal([[0, 1]], [[True, False]], -1)


if __name__ == "__main__":
    unittest.main()
