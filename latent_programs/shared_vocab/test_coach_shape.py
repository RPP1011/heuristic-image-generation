"""Test independent parts of the rear-car hypothesis on synthetic fixtures."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import coach_shape as coach
from .shape_search import insert_families


def fixture():
    image = np.full((160, 240, 3), 150, "u1")
    image[70:102, 92:148] = 90
    image[74:85, 100:140] = 25
    image[102:113, 94:146] = 18
    image[94:98, 112:128] = 215
    for x in (100, 140):
        image[86:92, x - 3 : x + 3] = [210, 40, 40]
    return image


class Coach(unittest.TestCase):
    def test_separate_lights_and_road_support(self):
        # Isolate the structural tests from the pre-existing body vote.
        image = fixture()
        with patch.object(coach, "_verify", return_value=0):
            proposed = coach.detect(None, image)
            self.assertTrue(proposed)
            placed = insert_families([], np.array([240, 160]), proposed, trace=True)
            self.assertEqual(len(placed), 1)
            part, q, proof = placed[0]
            self.assertEqual(part["role"], "car")
            self.assertEqual(proof["method"], "RGB rules")
            np.testing.assert_allclose(q.mean(0), [120, 94], atol=4)
            for region in (
                np.s_[86:92, 97:103],
                np.s_[94:98, 112:128],
                np.s_[74:85, 100:140],
                np.s_[102:113, 94:146],
            ):
                trial = image.copy()
                trial[region] = 90
                self.assertEqual(coach.detect(None, trial), [])
            self.assertEqual(coach.detect(None, image[:120]), [])
            self.assertEqual(coach.detect(None, image[:, :, ::-1]), [])

    def test_vote_veto_and_blank_images(self):
        with patch.object(coach, "_verify", return_value=-2) as vote:
            self.assertEqual(coach.detect(None, fixture()), [])
            self.assertTrue(vote.called)
        self.assertEqual(coach.detect(None, None), [])
        self.assertEqual(coach.detect(None, np.zeros_like(fixture())), [])

    def test_sample_positions_scale_with_light_separation(self):
        image = fixture()

        def measure(img, d):
            r, g, b = cv.split(img)
            return coach._measure(
                cv.cvtColor(img, cv.COLOR_RGB2GRAY),
                cv.subtract(r, cv.max(g, b)),
                [(120 * d, 89 * d, 40 * d)],
            )[0]

        np.testing.assert_allclose(
            measure(image, 1),
            measure(
                cv.resize(image, None, fx=2, fy=2, interpolation=cv.INTER_NEAREST), 2
            ),
            atol=0.01,
        )
