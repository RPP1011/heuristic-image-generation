"""Small synthetic checks for the public video preview loader."""

import io
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from motion import real


class PreviewTests(unittest.TestCase):
    def test_uniform_sampling_and_nearest_timestamp(self):
        t = np.linspace(0, 18, 200)
        subset = real._locations(t)
        np.testing.assert_array_equal(
            subset, np.linspace(0, 199, 12).round().astype(int)
        )
        with self.assertRaises(ValueError):
            real._locations(t[:8])

    def test_camera_plane_for_partial_orbit(self):
        t = np.linspace(0, np.radians(271), 200)
        matrices = np.tile(np.eye(3), (len(t), 1, 1))
        matrices[:, 0, 0] = matrices[:, 2, 2] = np.cos(t)
        matrices[:, 0, 2] = np.sin(t)
        matrices[:, 2, 0] = -np.sin(t)
        self.assertAlmostEqual(float(np.ptp(real._angles(matrices))), 271)

    def test_one_small_video_per_stratum(self):
        files = [
            SimpleNamespace(filename=f"s/c/{i:02}/rgb_video.mp4", compress_size=100 - i)
            for i in range(16)
        ]
        self.assertEqual(real._select(files[::-1]), [r.filename for r in files[1::2]])

    def test_window_and_member_integrity(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            z.writestr("ignored.pkl", b"x" * 4096)
            z.writestr(
                "a/b/c/rgb_video.mp4", b"example", compress_type=zipfile.ZIP_DEFLATED
            )
            z.writestr("other", b"abc")
        raw = stream.getvalue()
        with (
            patch.object(real, "SIZE", len(raw)),
            patch.object(real, "_fetch", side_effect=lambda i, j: raw[i:j]),
        ):
            self.assertEqual(real._read(raw[-1024:], "a/b/c/rgb_video.mp4"), b"example")
            with self.assertRaises(ValueError):
                real._read(raw[-1024:], "ignored.pkl")
