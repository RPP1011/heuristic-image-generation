"""Verify the detector's activation decomposition against the live scan."""

import unittest
from unittest.mock import patch

import numpy as np

from . import stroll_probe as probe
from . import stroll_shape as st


class ProbeTests(unittest.TestCase):
    def test_score_conservation_and_wrong_source(self):
        rng = np.random.default_rng(872)
        weights, _ = st.template()
        # Trigger peaks even on noise; leave the actual learned weights intact.
        with patch.object(st, "template", return_value=(weights, np.float32(4))):
            for shape in [(120, 160), (471, 319)]:
                rgb = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
                size = np.rint(np.array(shape[::-1]) * 160 / max(shape)).astype(int)
                peaks = st.peaks(rgb, size)
                self.assertGreater(len(peaks), 0)
                for row in peaks[::7]:
                    terms = probe.contributions(rgb, size, row)
                    self.assertAlmostEqual(
                        sum(probe.bands(terms).values()) + 4, row[0], delta=2e-5
                    )
                with self.assertRaises(ValueError):
                    probe.contributions(rgb, size, peaks[0] + [1, 0, 0, 0])
