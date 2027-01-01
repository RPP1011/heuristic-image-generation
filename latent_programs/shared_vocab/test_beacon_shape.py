"""Geometry controls for illuminated signal heads on generated scenes."""

import unittest

import cv2 as cv
import numpy as np

from .beacon_shape import DAY, NIGHT, detect


def proposals(image):
    return detect(cv.cvtColor(image, cv.COLOR_RGB2GRAY), image)


def night(centers, *, halo=True):
    image = np.full((240, 360, 3), 15, "u1")
    for x, y in centers:
        if halo:
            cv.circle(image, (x, y), 10, (248, 12, 12), -1)
        cv.circle(image, (x, y), 4, (255, 248, 236), -1)
    return image


def stack(recesses):
    image = np.full((240, 360, 3), 182, "u1")
    cv.rectangle(image, (154, 28), (186, 112), (33, 33, 33), -1)
    cv.circle(image, (170, 44), 8, (250, 15, 10), -1)
    for y in recesses:
        cv.circle(image, (170, y), 8, (57, 57, 57), -1)
        cv.circle(image, (170, y), 6, (6, 6, 6), -1)
    return image


class BeaconTests(unittest.TestCase):
    def test_requires_separated_row(self):
        centers = [(60, 42), (150, 45), (260, 49)]
        hits = proposals(night(centers))
        self.assertEqual(len(hits), 3)
        for score, parts, rule, trace in hits:
            self.assertEqual(rule, NIGHT)
            self.assertEqual(
                [role for role, q in parts], ["traffic_light", "signal_lens"]
            )
            self.assertTrue(trace["ambiguous_housing"])
            self.assertTrue(all(np.all((q >= 0) & (q <= 1)) for _, q in parts))
        self.assertEqual(proposals(night(centers[:-1])), [])
        self.assertEqual(proposals(night(centers, halo=False)), [])
        self.assertEqual(proposals(night([(40, 40), (40, 100), (40, 180)])), [])
        self.assertEqual(proposals(night([(40, 40), (65, 40), (90, 40)])), [])

    def test_reject_uneven_triple(self):
        self.assertEqual(proposals(night([(40, 40), (90, 40), (250, 40)])), [])

    def test_dark_lens_alignment(self):
        self.assertEqual(proposals(stack([])), [])
        self.assertEqual(proposals(stack([62])), [])
        hits = proposals(stack([62, 80]))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][2], DAY)
        self.assertEqual(len(proposals(cv.flip(stack([62, 80]), 1))), 1)

    def test_gray_abstains(self):
        self.assertEqual(detect(np.zeros((120, 160), "u1")), [])
        self.assertEqual(proposals(np.full((120, 160, 3), 127, "u1")), [])
