"""Check estimator and scorer on known geometry without seeing a real target."""

import unittest

import numpy as np

from .fit import aligned, dictionary, fit
from .score import raster, summarize


class TestParts(unittest.TestCase):
    def test_recover_two_separated_components(self):
        manual = [[11.5, 18.5, 8, 8, 0], [36.5, 26.5, 6, 6, 0]]
        union, first = raster(manual)
        self.assertGreater(union.sum(), first.sum())
        result = fit(union.astype("f"), list(dictionary()))
        self.assertEqual(len(result), 2)
        self.assertTrue(np.allclose(np.array(result)[:, :2], np.array(manual)[:, :2], atol=.6))
        self.assertLess(np.abs(raster(result)[0] - union).mean(), .02)

    def test_rotation_and_alignment(self):
        vertical, _ = raster([[14,24,15,4,90]])
        y, x = np.where(vertical >= .5)
        self.assertGreater(np.ptp(y), np.ptp(x)*3)
        images = np.stack([vertical, vertical[:, ::-1], vertical])
        field, selected, flip = aligned(images)
        np.testing.assert_array_equal(selected, [0,1,2])
        np.testing.assert_array_equal(flip, [False,True,False])
        np.testing.assert_allclose(field, vertical)
        np.testing.assert_allclose(images[1], vertical[:, ::-1])

    def test_weight_by_word_then_photo(self):
        low, high = np.zeros(5), np.ones(5)
        cases = {"alpha": {4: [low]*5, 8: [high, low]}, "beta": {9: [high]}}
        summary = summarize(cases, ["alpha", "beta", "other"])
        self.assertEqual(summary["missing"], ["other"])
        self.assertEqual(summary["mean"]["full"][0], .625)
        self.assertEqual(summary["gain"]["exchange"], [0.,0.,0.])


if __name__ == "__main__":
    unittest.main()
