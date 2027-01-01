"""Controls for combining the two local figure measurements."""

import unittest
from unittest.mock import patch

import numpy as np

from . import figure_shape, gait_shape


class TestFigure(unittest.TestCase):
    def test_reuse_does_not_change_early_gait_proposals(self):
        rng = np.random.default_rng(1123)
        for shape in ((120, 160, 3), (56, 80, 3), (12, 14, 3)):
            image = rng.integers(0, 255, shape, "u1")
            old, (_, peaks) = figure_shape.scan(image)
            self.assertEqual(len(old), len(gait_shape.detect(image)))
            self.assertLessEqual(len(peaks), 14)
            if min(shape[:2]) >= 24:
                direct = gait_shape.scan(gait_shape.luminance(image))
                np.testing.assert_array_equal(
                    peaks[peaks[:, 0] >= gait_shape.MINIMUM], direct
                )

    def test_step_profiles_do_not_use_a_specific_polarity(self):
        g = np.zeros((120, 160), "u1")
        g[16:26, 75:85] = 200
        g[26:89, 68:92] = 180
        r = np.array([[4, 80, 20, 10], [3, 36, 31, 14]])
        a = figure_shape.describe(g, r)
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(np.max(np.abs(a[0] - a[1])), 10)
        np.testing.assert_allclose(a[:1], figure_shape.describe(g, r[:1]), atol=0.0001)
        self.assertEqual(a.shape, (2, 346))
        self.assertEqual(
            figure_shape.detect(g, (120, 160), [], np.array([160, 120]), (g, r[:0])), []
        )

    def test_body_control_is_shared_and_preserves_original_measurements(self):
        g = np.arange(120 * 160, dtype="u1").reshape(120, 160)
        peaks = np.array([[3.2, 80, 23, 10, 0.5, 0.5, 0.5]])
        raw = gait_shape.describe(g, peaks)
        original = raw.copy()
        expected = raw.copy()
        expected[:, 0] = 4.4
        expected[:, 8] = 4.55
        ctrl = gait_shape.scores(expected)
        result = figure_shape.features(peaks, raw, figure_shape.describe(g, peaks))
        self.assertEqual((1, 355), result.shape)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_allclose(result[0, [0, 5]], [3.2, original[0, 7]])
        np.testing.assert_allclose(
            result[0, 6:9], [ctrl[0, 0], ctrl[0, 1], abs(ctrl[0, 3])]
        )

    def test_review_uncertainty_never_casts_a_negative_vote(self):
        from .measure_figure import vote

        args = (10, 5, 4, (1.0, 1.0))
        torso = [[5, 3, 15, 28]]
        self.assertEqual(vote(*args, [], torso), (1, 1))
        self.assertIsNone(vote(*args, [(10, 5, 4, "?")], torso))
        self.assertIsNone(vote(*args, [], [[9, 4, 11, 30]]))
        self.assertEqual(vote(*args, [], []), (-1, 0.105))
        self.assertEqual(vote(*args, [(10, 5, 4, None)], torso), (-1, 1))

    def test_small_figure_needs_stance_and_lateral_agreement(self):
        image = np.zeros((120, 160, 3), "u1")
        size = np.array([160, 120])

        def inspect(d, shift, stance):
            with patch("shared_vocab.census_shape.stance", return_value=stance):
                return figure_shape.select(
                    image,
                    (120, 160),
                    [],
                    size,
                    (120, 160),
                    np.array([[3.6, 80, 20, d]]),
                    np.array([[-0.5, 5.0, 2.32, shift]]),
                    [0.5],
                )

        self.assertTrue(inspect(5, 0, 1.3))
        self.assertFalse(inspect(5, 0, 0.2))
        self.assertFalse(inspect(5, 0.7, 1.3))
        self.assertFalse(inspect(10, 0, 1.3))

    def test_hidden_figures_leave_siblings_intact(self):
        size = np.array([160, 120])
        blocked = [
            (
                {"role": "zebra", "form": "hide"},
                np.array([[20, 0], [80, 0], [80, 120], [20, 120]]),
                "zebra",
            )
        ]

        def person(x):
            return (4, gait_shape.outline((120, 160), [4, x, 20, 10], [6, 2.32, 0]), {})

        self.assertIs(figure_shape.insert(blocked, size, [person(50)]), blocked)
        for trace in [True, False]:
            kept = figure_shape.insert(
                blocked, size, [person(50), person(110)], trace=trace
            )
            self.assertEqual(
                [p["role"] for p, _, _ in kept], ["person", "person_head", "zebra"]
            )
            self.assertEqual(kept[1][0]["parent"], 0)
            self.assertEqual(kept[1][1][:, 0].mean().round(), 110)
            self.assertIs(
                figure_shape.insert(kept, size, [person(110)], trace=trace), kept
            )
