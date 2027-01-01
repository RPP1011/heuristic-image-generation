"""Behavior of the optional feedback path without any image files."""

import unittest

import cv2 as cv
import numpy as np

from . import contour_feedback, feedback_checks, repeat_feedback
from .iterate import revise
from .test_scene_checks import fixture


def ring(cx, cy=50, radius=12):
    outline = np.array([cx, cy]) + radius * repeat_feedback.UNIT[::2]
    return ({"role": "orange", "form": "gold"}, outline, "initial")


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.size = np.array([160, 100])
        self.image = np.zeros((100, 160, 3), "u1")
        self.initial = [ring(28), ring(56)]
        for x in (28, 56, 84, 112):
            cv.circle(self.image, (x, 50), 12, (210, 210, 210), -1, cv.LINE_AA)

    def test_feedback_uses_pixels_and_requires_two_seeds(self):
        rows = self.initial
        empty = np.full_like(self.image, 75)
        self.assertIs(next(repeat_feedback.rounds(rows, self.size, empty)), rows)
        one = rows[:1]
        self.assertIs(next(repeat_feedback.rounds(one, self.size, self.image)), one)
        mixed = [rows[0], (dict(rows[1][0], role="bowl"), *rows[1][1:])]
        self.assertIs(next(repeat_feedback.rounds(mixed, self.size, self.image)), mixed)

    def test_one_front_per_pass(self):
        a, b, c = repeat_feedback.rounds(self.initial, self.size, self.image)
        self.assertEqual([len(a), len(b), len(c)], [3, 4, 4])
        self.assertIs(c, b)
        self.assertEqual(len(self.initial), 2)
        for result, expected in [(a, [28, 56, 84]), (b, [28, 56, 84, 112])]:
            centers = sorted(poly[:, 0].mean() for _, poly, _ in result)
            np.testing.assert_allclose(centers, expected, atol=1.5)
        self.assertEqual(
            len(feedback_checks.neighbors(self.initial, self.size, self.image)), 2
        )

    def test_anchor_and_replay(self):
        seed = fixture()
        image = np.zeros((120, 160, 3), "u1")
        image[24:94, 66:95] = 220
        states = list(contour_feedback.rounds(seed, [160, 120], image))
        for state in states:
            self.assertIs(state[1], seed[1])
            np.testing.assert_array_equal(state[0][1][[0, -1]], seed[0][1][[0, -1]])
            np.testing.assert_array_equal(state[0][1][:, 1], seed[0][1][:, 1])
        updated, log = feedback_checks.verified(seed, [160, 120], image)
        self.assertIn(0, log)
        self.assertGreater(log[0]["pass"], 0)
        np.testing.assert_array_equal(updated[0][1], states[log[0]["pass"] - 1][0][1])
        self.assertIs(updated[1], seed[1])

    def test_uniform_and_budget(self):
        flat = np.zeros_like(self.image)
        a, b, log = revise(self.initial, self.size, flat, flat)
        self.assertIs(a, self.initial)
        self.assertIs(b[0], self.initial[0])
        self.assertFalse(log)
        for operation in (repeat_feedback.rounds, contour_feedback.rounds):
            with self.assertRaises(ValueError):
                list(operation([], self.size, flat, passes=9))
