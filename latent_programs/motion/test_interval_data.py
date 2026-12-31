"""Synthetic calibration and temporal-separation checks. No videos are needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from motion import interval_data as interval


class IntervalTest(unittest.TestCase):
    def setUp(self):
        self.ids = 2 * np.arange(45)
        self.original = self.ids[::4]
        self.shield = self.original[interval.TARGET] - 4

    def test_source_intervals(self):
        arcs = interval._indices(self.ids, self.original, self.shield)
        for i, arc in enumerate(arcs):
            np.testing.assert_array_equal(arc, 12 * i + np.arange(5))
        observed = self.ids[np.concatenate(arcs)]
        self.assertFalse(np.isin(self.shield, observed).any())
        self.assertFalse(np.isin(self.original[interval.TARGET], observed).any())

    def test_reject_collisions(self):
        for collision in (
            self.original[0],
            self.original[1],
            self.ids[2],
            self.original[2],
            self.original[3],
        ):
            shield = self.shield.copy()
            shield[0] = collision
            with self.assertRaises(ValueError):
                interval._indices(self.ids, self.original, shield)
        with self.assertRaisesRegex(ValueError, "repeated"):
            interval._indices(
                np.insert(self.ids, 2, self.ids[2]), self.original, self.shield
            )
        with self.assertRaisesRegex(ValueError, "missing"):
            interval._indices(np.delete(self.ids, 4), self.original, self.shield)

    def test_decode_only_selected_frames(self):
        class FakeVideo:
            pos = -1
            closed = False

            def __init__(self):
                self.retrieved = []

            def isOpened(self):
                return True

            def get(self, _):
                return 24.0

            def grab(self):
                self.pos += 1
                return True

            def retrieve(self):
                self.retrieved.append(self.pos)
                return True, np.full((256, 256, 3), self.pos, np.uint8)

            def release(self):
                self.closed = True

        capture = FakeVideo()
        indices = np.concatenate(
            interval._indices(self.ids, self.original, self.shield)
        )
        meta = {"source_hw": np.full((len(self.ids), 2), 256)}
        refs = {
            k: np.full((128, 128, 3), k, np.uint8)
            for k in self.original[list(interval.v.SOURCE)]
        }
        with patch.object(interval.cv2, "VideoCapture", return_value=capture):
            gray = interval._decode("synthetic", meta, self.ids, indices, refs, 24.0)
        np.testing.assert_array_equal(capture.retrieved, self.ids[indices])
        np.testing.assert_array_equal(gray[:, 0, 0], self.ids[indices])
        self.assertTrue(capture.closed)
        refs[0][0, 0, 0] = 1
        with (
            patch.object(interval.cv2, "VideoCapture", return_value=FakeVideo()),
            self.assertRaises(AssertionError),
        ):
            interval._decode("synthetic", meta, self.ids, indices, refs, 24.0)

    def test_read_only(self):
        n = len(self.ids)
        with (
            TemporaryDirectory() as temp,
            patch.object(interval.v, "ROOT", Path(temp)),
            patch.object(interval, "CACHE", Path(temp)),
        ):
            np.savez(
                Path(temp) / "real.npz",
                ids=["example"],
                frame_indices=self.original[None],
                sha256=["exampledigest"],
            )
            with self.assertRaises(FileNotFoundError):
                interval.read("real", 0)
            np.savez(
                Path(temp) / "example.npz",
                frame_indices=self.ids,
                original=self.original,
                shield=self.shield,
                sha256="exampledigest",
                source_hw=np.full((n, 2), 256),
                R=np.tile(np.eye(3), (n, 1, 1)),
                T=np.c_[self.ids, np.zeros((n, 2))],
                focal_length=np.full((n, 2), 2.0),
                principal_point=np.zeros((n, 2)),
                distortion=np.zeros((n, 1)),
                gray=np.broadcast_to(
                    np.arange(20, dtype=np.uint8)[:, None, None], (20, 256, 256)
                ),
            )
            arcs = interval.read("real", 0)
            self.assertEqual(len(arcs), 4)
            for i, (gray, cams, ids) in enumerate(arcs):
                np.testing.assert_array_equal(gray[:, 0, 0], i * 5 + np.arange(5))
                np.testing.assert_array_equal(ids, 24 * i + 2 * np.arange(5))
                np.testing.assert_array_equal([cam.center[0] for cam in cams], -ids)
                np.testing.assert_array_equal(cams[0].focal, [128, 128])
                np.testing.assert_array_equal(cams[0].principal, [63.5, 63.5])


if __name__ == "__main__":
    unittest.main()
