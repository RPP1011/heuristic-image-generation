import unittest

import cv2 as cv
import numpy as np

from .spines_shape import _base_supported, detect


def shelf():
    rng = np.random.default_rng(0)
    image = np.full((64, 96, 3), 185, dtype="u1")
    x = 27
    edges = [x]
    for n in [3, 2, 4, 3, 2, 3, 2, 3, 2, 2, 3, 2, 3, 3, 2, 2]:
        pigment = rng.integers(50, 160, 3)
        print_grain = rng.integers(-11, 11, (11, 1, 1))
        image[0:11, x : x + n] = pigment + print_grain
        x += n
        edges.append(x)
    return image, edges


class SpineRowTest(unittest.TestCase):
    def test_independent_volumes_from_translated_partial_shelf(self):
        image, edges = shelf()
        for shift in (-8, 9):
            g = np.roll(image, shift, axis=1)
            found = detect(cv.cvtColor(g, cv.COLOR_RGB2GRAY), g)
            self.assertGreaterEqual(len(found), 6)
            for _, parts, _, _ in found:
                [(role, q)] = parts
                self.assertEqual(role, "book")
                (x, top), (r, foot) = np.rint(q[[0, 2]] * g.shape[1::-1]).astype(int)
                self.assertEqual((top, foot), (0, 11))
                self.assertEqual(edges[edges.index(x - shift) + 1], r - shift)

    def test_support_must_intersect_seam_ends(self):
        g, edges = shelf()
        columns = np.asarray(edges[1:-1]) - 1
        self.assertTrue(_base_supported(g, 11, columns))
        self.assertFalse(_base_supported(g, 10, columns))
        self.assertFalse(_base_supported(g, 12, columns))

    def test_no_books_on_periodic_panel_or_textured_surface(self):
        g, _ = shelf()
        g[:11] = np.tile(g[:11, 39:45], (1, 16, 1))
        self.assertFalse(detect(cv.cvtColor(g, cv.COLOR_RGB2GRAY), g))
        g, _ = shelf()
        for k in range(11):
            g[k] = np.roll(g[k], 3 * k, axis=0)
        self.assertFalse(detect(cv.cvtColor(g, cv.COLOR_RGB2GRAY), g))
