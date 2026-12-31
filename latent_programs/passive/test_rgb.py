import unittest

import numpy as np

from .rgb import METHODS, extrapolate, forecast, pool_motion, targets


class FlowTest(unittest.TestCase):
    def test_backward_coordinate_convention(self):
        # A different velocity in the second camera catches accidental stream mixing.
        rng = np.random.default_rng(3201)
        texture = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
        clip = np.stack(
            [[np.roll(texture, (t, 2 * t), axis=(0, 1)), texture] for t in range(11)]
        )
        old = clip.copy()
        fields = forecast(clip)
        np.testing.assert_array_equal(clip, old)
        for method in ("dis", "farneback", "phase", "dis_two"):
            fields_m = fields[method]
            motion = np.median(fields_m[:, 0, 24:-24, 24:-24], axis=(1, 2))
            np.testing.assert_allclose(
                motion, [[2, 1], [4, 2]], atol=0.20, err_msg=method
            )
            stationary = np.median(fields_m[:, 1, 24:-24, 24:-24], axis=(1, 2))
            np.testing.assert_allclose(stationary, 0, atol=0.04)
        self.assertFalse(fields["still"].any())

    def test_weighting(self):
        def view(n, value):
            return {
                "count": {"moving_mm": n},
                "epe": {"moving_mm": dict.fromkeys(METHODS, value) if n else None},
            }

        robot = {
            "horizons": {
                "1": {"views": [view(0, 0), view(1, 0)]},
                "2": {"views": [view(3, 4)]},
            }
        }
        self.assertAlmostEqual(pool_motion(robot)["dis"], 3.0)

    def test_future_frame_rejected(self):
        with self.assertRaises(ValueError):
            forecast(np.zeros((12, 1, 32, 32, 3), np.uint8))

    def test_acceleration(self):
        # Most recent displacement 3, preceding displacement 1.
        self.assertEqual(extrapolate(3, 4, 2), {"dis": 6, "dis_two": 4, "dis_accel": 9})

    def test_per_link_projection(self):
        links = np.full((8, 8), -1)
        depth = np.full((8, 8), 1000)
        links[2, 2:5] = [0, 1, 2]
        depth[2, 4] = 0
        pose = np.eye(4)
        pose[:3, 3] = [0.1, 0.2, -0.8]
        pose[:2, :2] = [[0, -1], [1, 0]]
        transforms = np.tile(np.eye(4), (3, 1, 1))
        transforms[1, :3, 3] = [-0.01, 0.02, 0]
        (y, x), truth, groups = targets(depth, links, pose, 100, transforms)
        np.testing.assert_array_equal(y, [2, 2])
        np.testing.assert_array_equal(x, [2, 3])
        np.testing.assert_allclose(truth, [[0, 0], [2, -1]], atol=1e-8)
        np.testing.assert_array_equal(groups["moving_mm"], [False, True])
        np.testing.assert_array_equal(groups["stationary"], [True, False])

    def test_optical_axis_and_resize(self):
        # Center row is 3 for an 8px image. Approaching camera leaves center fixed.
        links = np.full((8, 8), -1)
        links[3, 4:6] = 0
        depth = np.full((8, 8), 1000)
        transforms = np.eye(4)[None]
        transforms[0, 2, 3] = 0.5
        _, truth, groups = targets(depth, links, np.eye(4), 100, transforms)
        np.testing.assert_allclose(truth, [[0, 0], [1, 0]])
        np.testing.assert_array_equal(groups["moving_mm"], [True, True])
        np.testing.assert_array_equal(groups["moving_px"], [False, True])
