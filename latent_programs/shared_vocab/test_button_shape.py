"""Positive and negative controls for key arrays and their enclosures."""

import unittest

import cv2
import numpy as np

from .button_shape import propose, verify


def keyboard(casing=True, stagger=True):
    g = np.full((120, 160), 168, "u1")
    if casing:
        cv2.rectangle(g, (19, 41), (142, 83), 45, -1)
    for j in range(5):
        for k in range(15):
            x = 26 + 7 * k + j % 2 * 3 * stagger
            y = 48 + 7 * j
            cv2.rectangle(g, (x - 2, y - 2), (x + 2, y + 2), 245, -1)
    return g


class KeyArray(unittest.TestCase):
    def test_keyboard(self):
        board = keyboard()
        for frame in (board, 255 - board, board[:, ::-1]):
            [(score, [(name, q)])] = propose(frame)
            self.assertEqual(name, "keyboard")
            self.assertTrue(0.8 <= score <= 1)
            self.assertTrue(3 <= len(q) <= 12)
            np.testing.assert_allclose(q.min(0), [19, 41], atol=10)
            np.testing.assert_allclose(q.max(0), [142, 83], atol=10)

    def test_keys_without_a_casing(self):
        self.assertFalse(list(propose(keyboard(casing=False))))

    def test_blinds(self):
        stripes = np.tile(np.arange(160) % 8 < 4, (112, 1))
        self.assertFalse(list(propose(stripes.astype("u1") * 255)))

    def test_blank(self):
        self.assertFalse(list(propose(np.full((160, 97), 224, "u1"))))

    def test_staggered_phase(self):
        q = np.array([[19, 41], [142, 41], [142, 83], [19, 83]])
        for g in [keyboard(), 255 - keyboard()]:
            np.testing.assert_allclose(verify(g, q), q)
        self.assertIsNone(verify(keyboard(stagger=False), q))
        self.assertIsNone(verify(np.zeros_like(g), q))
