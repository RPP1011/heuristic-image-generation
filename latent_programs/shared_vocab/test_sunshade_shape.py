"""Synthetic controls for shade valances and converging struts."""

import unittest

import cv2 as cv
import numpy as np

from shared_vocab.sunshade_shape import detect


class SunshadeTests(unittest.TestCase):
    def test_clipped_valance_requires_a_continuing_pole(self):
        gray = np.full((120, 160), 220, "u1")
        gray[:24] = 100
        for x in range(0, 150, 30):
            cv.rectangle(gray, (x + 3, 17), (x + 27, 32), 96, -1)
            cv.ellipse(gray, (x + 15, 32), (12, 8), 0, 0, 180, 96, -1)
        self.assertEqual(detect(gray), [])
        gray[8:95, 73:77] = 10
        for view in (gray, gray[:, ::-1]):
            [(score, parts, _, details)] = detect(view)
            self.assertEqual(details["scallops"], 4)
            self.assertEqual(parts[0][0], "umbrella")
            self.assertLessEqual(len(parts[0][1]), 12)
            self.assertGreater(score, 0)
        gray[41:] = 220
        self.assertEqual(detect(gray), [])

    def test_flat_panel_on_a_post_needs_ribs(self):
        gray = np.full((120, 160), 35, "u1")
        cv.ellipse(gray, (80, 40), (64, 24), 0, 0, 360, 210, -1)
        gray[40:99, 79:81] = 10
        self.assertEqual(detect(gray), [])
        for angle in np.arange(0, 2 * np.pi, np.pi / 4):
            tip = (int(80 + 61 * np.cos(angle)), int(40 + 21 * np.sin(angle)))
            cv.line(gray, (80, 40), tip, 10, 1)
        [(_, parts, _, details)] = detect(gray)
        self.assertEqual([role for role, _ in parts], ["umbrella", "umbrella_shaft"])
        self.assertGreaterEqual(details["ribs"], 4)
        self.assertAlmostEqual(details["hub"], 0.5, places=1)
        self.assertAlmostEqual(parts[1][1][:, 1].max(), 99 / 120, delta=0.03)
        gray[67:] = 35
        self.assertTrue(
            all(
                role != "umbrella_shaft"
                for _, parts, _, _ in detect(gray)
                for role, _ in parts
            )
        )

    def test_empty(self):
        for shape in ((6, 5), (160, 110)):
            self.assertEqual(detect(np.zeros(shape, "u1")), [])
