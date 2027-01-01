"""Check isolation of camera evidence, contour matching and editable hierarchy."""

import unittest
from unittest.mock import patch

import numpy as np

from . import bezel_shape as device
from .anchor_shape import scan, windows
from .coverage_study import devices
from .measure_anchors import flip
from .measure_bezel import classify
from .notebook_shape import _screens


class TestAnchors(unittest.TestCase):
    def test_uniform_and_noise_controls(self):
        rng = np.random.default_rng(2932)
        for g in [
            np.zeros((80, 160), "u1"),
            np.indices((120, 160)).sum(0).astype("u1") % 6 * 45,
            rng.integers(0, 255, (110, 160), "u1"),
        ]:
            self.assertEqual(device.select(g, device.candidates(g)), [])

    def test_small_panel_needs_broader_pass(self):
        g = np.zeros((120, 160), "u1")
        g[39:51, 41:59] = 210
        self.assertFalse(list(_screens(g)))
        q = next(_screens(g, broad=True))
        self.assertEqual(classify(q, [["laptop", "front", 40, 38, 60, 70]]), "-")
        self.assertEqual(classify(q, [["lid", "front", 40, 38, 60, 53]]), "lid")
        # A rectangle on a flat surface is insufficient on its own.
        self.assertFalse(device.select(g, device.candidates(g)))

    def test_assignment_keeps_neighbors_and_follows_parent(self):
        size = np.array([160, 120])
        shape = np.array([[0.05, 0.1], [0.39, 0.1], [0.39, 0.5], [0.05, 0.5]])
        q = (shape * size).tolist()
        initial = [
            [{"form": "panel"}, q, "unknown"],
            [{"role": "car"}, q, "car"],
            [{"role": "windshield", "parent": 1}, q, "glass"],
        ]
        record = {"size": size.tolist(), "selected": initial}
        found = [
            (2.0, 2.0, [("tv", shape + x), ("display", shape + x)])
            for x in [[0, 0], [0.01, 0], [0.5, 0]]
        ]
        result = devices(record, found)
        rows = result["selected"]
        self.assertEqual(
            [t[0]["role"] for t in rows],
            ["car", "windshield", "tv", "display", "tv", "display"],
        )
        self.assertEqual(
            [t[0].get("parent") for t in rows], [None, 0, None, 2, None, 4]
        )
        self.assertIs(devices(result, found), result)
        self.assertEqual(initial[2][0]["parent"], 1)
        crowded = initial * 32
        self.assertIs(device.insert(crowded, size, found), crowded)
        traced = device.insert([], size, found[:1], trace=True)
        self.assertTrue(traced[0][2]["uncertain"])
        self.assertEqual(traced[0][2]["rule"], device.RULE)

    def test_inference_reads_only_shared_coefficients(self):
        g = np.zeros((120, 160), "u1")
        g[35:80, 45:115] = 150
        device.parameters.cache_clear()
        source = device.HERE / "bezel_votes.json"
        data = source.read_bytes()
        with patch("pathlib.Path.read_bytes", autospec=True, return_value=data) as read:
            device.candidates(g)
        read.assert_called_once_with(source)

    def test_orientation_grid_and_reflection(self):
        g = np.random.default_rng(12).integers(0, 255, (120, 160), "u1")
        a, d, x, y = next(windows(g))
        self.assertEqual(a.shape, (len(y), len(x), 9, 9, 8))
        self.assertEqual(d, 15)
        np.testing.assert_array_equal(flip(flip(a[0])), a[0])
        self.assertEqual(scan(g, np.zeros((1, 648), "f"), 1), [[]])
