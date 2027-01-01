"""Two-scale verification with independent evidence and correspondence controls."""

import unittest
from unittest.mock import patch

import numpy as np

from . import panel_retry
from .test_workstation_shape import frame


class PanelRetryTests(unittest.TestCase):
    def test_recovery_requires_a_corresponding_native_panel(self):
        gray, q = frame()
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        size = np.array(gray.shape[::-1]) * 4

        def panel(u):
            return ({"form": "panel"}, u * 4, {"method": "test"})

        native = [panel(q + [3, 0]), panel(q + [45, 8])]
        with patch.object(
            panel_retry.frames, "detect", return_value=[(q, [])]
        ) as search:
            result = panel_retry.retry(native, size, rgb, gray)
            self.assertEqual(
                [a.get("role") for a, _, _ in result], ["tv", "display", None]
            )
            self.assertEqual(result[1][0]["parent"], 0)
            self.assertGreater(result[0][2]["scale_iou"], 0.50)
            self.assertIs(result[2][1], native[1][1])
            self.assertIs(panel_retry.retry(result, size, rgb, gray), result)
            self.assertEqual(search.call_count, 1)
            other = native[1:]
            self.assertIs(panel_retry.retry(other, size, rgb, gray), other)
            self.assertIs(
                panel_retry.retry(native, size, rgb, np.zeros_like(gray)), native
            )
            self.assertNotIn("role", native[0][0])

    def test_skip_empty_and_owned_panels(self):
        _, q = frame()
        with patch.object(panel_retry.frames, "detect") as search:
            for rows in (
                [],
                [({"role": "laptop", "form": "panel"}, q, {})],
                [({"form": "panel"}, q, {}), ({"form": "panel", "parent": 0}, q, {})],
            ):
                self.assertIs(panel_retry.retry(rows, None, None, None), rows)
            search.assert_not_called()

    def test_self_crossing_outline_is_ineligible(self):
        _, q = frame()
        self.assertEqual(panel_retry.overlap(q[[1, 0, 2, 3]], q), 0.0)
