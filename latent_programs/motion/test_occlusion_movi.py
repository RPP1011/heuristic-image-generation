import json
import unittest

import numpy as np

from motion.occlusion_movi import prepare


def _scene():
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (24, 1))
    seg = np.zeros((24, 128, 128), np.uint8)
    seg[:, 20:50, 20:50] = 1
    seg[:, 60:70, 60:70] = 2
    seg[:, 70:100, 80:100] = 3
    seg[:, 75:90, 5:20] = 4
    centers = np.zeros((4, 24, 3))
    centers[..., 2] = -5
    centers[2, 8, 0] = 1  # nominally static but knocked out of place
    return {
        "id": "synthetic",
        "pose": np.zeros((24, 3)),
        "quat": quat,
        "focal": 100.0,
        "seg": seg,
        "depth": np.full(seg.shape, 5.0),
        "flow": np.zeros((*seg.shape, 2)),
        "rgb": np.broadcast_to(
            np.arange(24, dtype=np.uint8)[:, None, None, None], (*seg.shape, 3)
        ),
        "dynamic": np.array([False] * 4 + [True]),
        "centers": centers,
        "attitudes": np.tile(quat, (4, 1, 1)),
    }


class MoviAdapterTest(unittest.TestCase):
    def test_cameras_and_source_only_selection(self):
        s = _scene()
        cams, rgb, arc, clicks, xy, seen, inside, detail = prepare(s)
        json.dumps(detail, allow_nan=False)
        low, high, views, ids = arc
        self.assertEqual(len(cams), 12)
        self.assertEqual(rgb.shape, (12, 128, 128, 3))
        np.testing.assert_array_equal(ids, np.arange(4))
        np.testing.assert_array_equal(rgb[:, 0, 0, 0], detail["frames"])
        self.assertEqual(detail["target_frames"], [5, 11, 17, 23])
        self.assertTrue(set(detail["target_frames"]).isdisjoint(ids))
        self.assertEqual(low.shape, (4, 128, 128))
        self.assertEqual(high.shape, (4, 512, 512))
        self.assertIs(views[-1], cams[1])
        self.assertEqual(set(detail["click_ids"]), {1, 2})
        self.assertEqual(len(np.unique(clicks, axis=0)), 36)
        np.testing.assert_allclose(xy, np.tile(clicks, (4, 1, 1)))
        self.assertTrue(seen.all() and inside.all())
        self.assertLess(max(detail["flow_error_px"]), 1e-10)

    def test_occluded_then_visible_and_out_of_frame(self):
        s = _scene()
        original = prepare(s)[3]
        s["seg"][5] = 4  # nearer moving blocker
        s["depth"][5] = 3.0
        s["depth"][17] = 4.0  # same instance, different surface
        s["pose"][23, 0] = 10.0
        _, _, _, clicks, _, seen, inside, detail = prepare(s)
        np.testing.assert_array_equal(clicks, original)
        np.testing.assert_array_equal(seen.sum(axis=1), [0, 36, 0, 0])
        np.testing.assert_array_equal(inside.sum(axis=1), [36, 36, 36, 0])
        self.assertEqual(detail["dynamic_nearer"], 36)
        self.assertEqual(detail["nearer"], 72)

    def test_no_static_objects(self):
        s = _scene()
        s["dynamic"][1:] = True
        _, _, _, clicks, xy, seen, inside, detail = prepare(s)
        self.assertEqual(clicks.shape, (0, 2))
        self.assertEqual(xy.shape, (4, 0, 2))
        self.assertEqual(inside.shape, seen.shape)
        self.assertEqual(detail["click_ids"], [])


if __name__ == "__main__":
    unittest.main()
