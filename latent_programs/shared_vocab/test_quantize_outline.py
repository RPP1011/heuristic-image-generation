"""Round-trip a tiny bar across the encoder's aspect-preserving transform."""

import unittest

import numpy as np

from .coverage_study import latent
from .quantize_outline import encode
from .replay_labels import project
from .review_parts import mask


class QuantizationTest(unittest.TestCase):
    def test_all_small_integer_rectangles_keep_covered_pixels(self):
        for wh in ((160, 120), (109, 160), (160, 97), (103, 137)):
            for x in range(21):
                for w, h in ((2, 4), (3, 19), (31, 3)):
                    q = np.array(
                        [[x, 28], [x + w, 28], [x + w, 28 + h], [x, 28 + h]], float
                    )
                    rec = latent(wh, [({"form": "panel"}, q, "test")], "")
                    p = project(rec, wh)[0][1]
                    np.testing.assert_array_equal(mask(wh, q), mask(wh, p))
                    self.assertLess(abs(p - q).max(), 1)

    def test_nearest_rounding_elsewhere(self):
        box = np.array([[1, 1], [3, 1], [3, 22], [1, 22]], float)
        for q, s in [
            (box, 0.64),
            (box + 0.2, 1.6),
            (box * 5, 1.6),
            (box[:3], 1.6),
            (box + [[-1, 2], [0, 0], [0, 0], [0, 0]], 1.6),
            (box[[0, 1, 1, 3]], 1.6),
        ]:
            self.assertEqual(
                encode(q, s, 0), np.rint(q * s).astype(int).ravel().tolist()
            )
