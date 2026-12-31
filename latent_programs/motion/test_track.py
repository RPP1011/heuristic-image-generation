"""Procedural textures with known trajectories. No footage or annotations."""

import unittest

import cv2
import numpy as np

from motion.track import observe


def texture(side, seed):
    noise = np.random.default_rng(seed).integers(
        256, size=(side, side, 3), dtype=np.uint8
    )
    return cv2.GaussianBlur(noise, (3, 3), 0.7)


def warp(frame, m):
    return cv2.warpAffine(
        frame, np.float32(m), (128, 128), borderMode=cv2.BORDER_REFLECT
    )


def shift(frame, x, y):
    return warp(frame, [[1, 0, x], [0, 1, y]])


class TestTrack(unittest.TestCase):
    def setUp(self):
        self.bg = texture(128, 9)

    def test_translations_at_present(self):
        frames = [shift(self.bg, -6, 5), shift(self.bg, -4, 3), self.bg]
        obs = observe(frames)
        self.assertGreater(obs["previous_valid"].mean(), 0.70)
        self.assertTrue((obs["previous_valid"] <= obs["valid"]).all())
        self.assertLessEqual(obs["error"][obs["valid"]].max(), 1.25)
        for name, expected in [
            ("previous", [2, -2]),
            ("flow", [4, -3]),
            ("camera", [4, -3]),
        ]:
            a = obs[name]
            self.assertEqual(a.shape, (32, 32, 2))
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_allclose(np.median(a, axis=(0, 1)), expected, atol=0.15)
        for name, value in observe(frames).items():
            np.testing.assert_array_equal(value, obs[name])

    def test_moving_object_on_moving_camera(self):
        patch = texture(48, 23)
        frames = []
        for t in (-2, -1, 0):
            image = shift(self.bg, 2 * t, t)
            x, y = 40 - 3 * t, 40 + 2 * t
            image[y : y + 48, x : x + 48] = patch
            frames.append(image)
        result = observe(frames)
        for key in ("flow", "previous", "forecast", "camera"):
            motion = np.median(result[key][13:19, 13:19], axis=(0, 1))
            expected = (2, 1) if key == "camera" else (-3, 2)
            np.testing.assert_allclose(motion, expected, atol=0.25)

    def test_rotating_camera(self):
        def transform(t):
            return cv2.getRotationMatrix2D((63.5, 63.5), 5 * t, 1.02**t)

        frames = [warp(self.bg, transform(t)) for t in (-2, -1, 0)]
        obs = observe(frames)
        axis = np.arange(32) * 4.0 + 1.5
        points = np.stack(np.meshgrid(axis, axis), axis=-1)
        earlier = cv2.transform(points, transform(-1))
        later = cv2.transform(points, transform(1))
        for key, expected in [
            ("camera", points - earlier),
            ("forecast", later - points),
        ]:
            self.assertLess(
                np.median(np.linalg.norm(obs[key] - expected, axis=2)), 0.25
            )

    def test_textureless_and_lost_links(self):
        blank = np.zeros_like(self.bg)
        obs = observe([blank] * 3)
        self.assertEqual(obs["valid"].dtype, np.bool_)
        self.assertFalse(obs["valid"].any())
        np.testing.assert_array_equal(obs["error"], 128)
        np.testing.assert_array_equal(obs["forecast"], 0)
        obs = observe([blank, shift(self.bg, -2, -1), self.bg])
        self.assertFalse(obs["previous_valid"].any())
        self.assertGreater(obs["valid"].mean(), 0.7)
        np.testing.assert_array_equal(obs["previous"], obs["flow"])
        self.assertTrue(all(np.isfinite(v).all() for v in obs.values()))

    def test_invalid(self):
        for frames in (
            [self.bg] * 4,
            [self.bg.astype(float)] * 3,
            [self.bg[..., 0]] * 3,
        ):
            with self.assertRaises(ValueError):
                observe(frames)
