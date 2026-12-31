import unittest

import numpy as np

from tree.program import edit

from .commands import at, override
from .compare import change, measure
from .read import Decoder, quantize
from .transport import Bound, forecast


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "points": np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]], float),
            "codes": np.array(
                [[0, 0, 800, 3, 2, 1], [0, 620, 0, 100, 0, 35], [0, 0, 0, 0, 0, 100]],
                np.int16,
            ),
            "masks": np.array([[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]], bool),
            "parent": np.array([-1, 0, 1]),
        }
        self.q = np.array([0.37, 0.56, 0.79])

    def test_match_program_and_derivative(self):
        for mode in ("tree", "add"):
            d = Decoder(self.model, mode, limit=0)
            pts, jac = d.forward(self.q, True)
            np.testing.assert_allclose(pts, edit(self.model, self.q, mode), atol=1e-9)
            for i, step in enumerate(np.eye(3) * 1e-6):
                approx = (d.forward(self.q + step) - d.forward(self.q - step)) / 2e-6
                np.testing.assert_allclose(jac[:, i], approx, atol=1e-8)

    def test_transfer(self):
        for mode in ("tree", "add"):
            source = edit(self.model, self.q, mode)
            b = Bound(self.model, source, self.q[None], mode)
            np.testing.assert_array_equal(b.labels, [0, 1, 3, 7])
            for q in (self.q, 1 - self.q, np.zeros(3)):
                np.testing.assert_allclose(
                    b.pose(q), edit(self.model, q, mode), atol=1e-9
                )

    def test_forecast(self):
        q = np.array([[210, 80, 10], [180, 120, 20], [120, 180, 36]], dtype=np.uint8)
        np.testing.assert_array_equal(at(q, 2), q[2])
        np.testing.assert_array_equal(at(q, 3), [45, 250, 55])
        np.testing.assert_array_equal(at(q, 4), [0, 255, 77])
        np.testing.assert_array_equal(forecast(q.astype(float), 2, 0), [0, 300, 68])
        np.testing.assert_array_equal(quantize([-0.01, 0.5, 1.1]), [0, 128, 255])
        with self.assertRaises(ValueError):
            at(q, 13)

    def test_override(self):
        q = np.array([17, 94, 123], np.uint8)
        np.testing.assert_array_equal(override(q, {"B": 255}), [17, 255, 123])
        np.testing.assert_array_equal(q, [17, 94, 123])
        for bad in (
            {"B": True},
            {"B": -1},
            {"B": 256},
            {"D": 0},
            {"AA": 5},
            {"A": 1.5},
        ):
            with self.assertRaises(ValueError):
                override(q, bad)

    def test_changes(self):
        x = np.full((1, 4, 3), 200, np.uint8)
        y = x.copy()
        y[0, :, 0] = [168, 169, 10, 200]
        a = (x, np.array([[1, 1, 0, 1]], bool))
        b = (y, np.array([[1, 1, 0, 0]], bool))
        c = (x, np.array([[0, 0, 0, 1]], bool))
        np.testing.assert_array_equal(change(a, b), [[1, 0, 0, 1]])
        scores = measure(a, b, a, c)
        self.assertEqual(scores["excess"], 1)
        self.assertEqual(scores["missed"], 1)
        self.assertAlmostEqual(scores["change"], 1 / 3)
        self.assertIsNone(measure(a, a, a, a)["change"])
