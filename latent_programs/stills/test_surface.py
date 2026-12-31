import unittest

import numpy as np

from motion.view3d import Camera

from .surface import render, unpack


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(
            np.eye(3), np.zeros(3), np.full(2, 128.0), np.full(2, 63.5), 0
        )
        self.origin = np.array([0.0, 0.0, 2.0]) + 0.5 / 128

    def sample(self, xyz, tags):
        return np.asarray(xyz, float).reshape(-1, 3), (
            self.origin,
            1.0,
            [self.camera],
            np.asarray(tags, np.uint8).reshape(-1, 3),
        )

    def test_packed_and_hidden(self):
        red = [124, 0, 31]
        blue = [0, 31, 31]
        green = [3, 224, 31]
        p, e = self.sample([[0, 0, 2], [0, 0, 2.75]], [red, green])
        _, xyz, colors, _ = unpack(p, e)
        np.testing.assert_allclose(xyz, p)
        np.testing.assert_allclose(colors, [[255, 0, 0], [0, 255, 0]])
        a, mask = render(p, e, self.camera, np.array([1, 0]))
        _, e2 = self.sample(p, [red, blue])
        b, mask2 = render(p, e2, self.camera, np.array([1, 0]))
        np.testing.assert_array_equal(mask, mask2)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(mask.any())

    def test_blank(self):
        for xyz, tags in [([], []), ([[0, 0, 6]], [[0, 0, 31]])]:
            p, e = self.sample(xyz, tags)
            im, mask = render(p, e, self.camera, np.zeros(len(p)))
            self.assertFalse(mask.any())
            self.assertEqual(im.dtype, np.uint8)
            self.assertTrue((im == 232).all())

    def test_gap(self):
        p, e = self.sample(
            [[-6 / 128, 0, 2], [6 / 128, 0, 2]], [[0, 31, 31], [0, 31, 31]]
        )

        def raster(flags, mode):
            return render(p, e, self.camera, np.array(flags), side=256, mode=mode)[1]

        self.assertTrue(raster([1, 1], "surface")[128, 128])
        self.assertFalse(raster([1, 0], "surface")[128, 128])
        self.assertTrue(raster([1, 0], "ungated")[128, 128])
        self.assertFalse(raster([1, 1], "narrow")[128, 128])

    def test_no_wrap(self):
        p, e = self.sample(
            [[-122 / 128, 0, 2], [122 / 128, 0, 2]], [[0, 31, 31], [0, 31, 31]]
        )
        mask = render(p, e, self.camera, np.array([0, 0]), side=256)[1]
        self.assertFalse(mask[:, [0, -1]].any())


class RegularizerTest(unittest.TestCase):
    def test_cost_and_axis_symmetry(self):
        from .real import regularize

        rng = np.random.default_rng(15)
        costs = rng.uniform(0, 35, (6, 7, 9)).astype("f")
        pixels = rng.uniform(0, 255, (6, 7, 3)).astype("f")
        out = regularize(costs, pixels)
        self.assertTrue((out >= costs).all())
        rev = regularize(costs.swapaxes(0, 1), pixels.swapaxes(0, 1)).swapaxes(0, 1)
        np.testing.assert_allclose(out, rev, atol=0.0001)
        np.testing.assert_array_equal(regularize(np.zeros_like(costs), pixels), 0)
