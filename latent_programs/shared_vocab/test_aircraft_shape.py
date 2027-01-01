"""Synthetic silhouettes isolate pose and binding from scene or class priors."""

import unittest

import cv2
import numpy as np

from .aircraft_shape import propose


def swept_wings(width=84, angle=0):
    gray = np.full((110, 160), 205, "u1")
    # Narrow fuselage, two swept wings, smaller pair of tail surfaces.
    profile = np.array(
        [
            [0, 5],
            [6, 7],
            [7, 13],
            [48, 13],
            [31, -18],
            [36, -18],
            [62, 13],
            [96, 13],
            [100, 17],
            [96, 21],
            [62, 21],
            [36, 52],
            [31, 52],
            [48, 21],
            [7, 21],
            [6, 27],
            [0, 29],
        ]
    )
    a = np.deg2rad(angle)
    axes = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    polygon = np.rint((profile - [50, 12]) @ axes * width / 100 + [80, 55]).astype("i")
    cv2.fillPoly(gray, [polygon], 40)
    return gray


class AircraftShapeTest(unittest.TestCase):
    def test_project_wings_back_to_image(self):
        for width in (64, 84, 110):
            for angle in (-12, 0, 12):
                gray = swept_wings(width, angle)
                with self.subTest(width=width, angle=angle):
                    [(_, parts)] = list(propose(gray))
                    self.assertEqual(
                        [name for name, _ in parts],
                        ["airplane", "aircraft_wing", "aircraft_wing"],
                    )
                    centers = []
                    for _, q in parts[1:]:
                        self.assertTrue(3 <= len(q) <= 12)
                        centers.append(q.mean(0))
                        region = cv2.fillPoly(
                            np.zeros_like(gray), [np.rint(q - 0.5).astype("i")], 1
                        )
                        self.assertGreater(np.mean(gray[region > 0] < 100), 0.50)
                    self.assertGreater(
                        np.linalg.norm(centers[0] - centers[1]), width * 0.28
                    )

    def test_two_disjoint_objects_survive_suppression(self):
        a = swept_wings(64)
        gray = np.minimum(np.roll(a, -39, axis=1), np.roll(a, 39, axis=1))
        for image in (gray, 255 - gray):
            centers = sorted(parts[0][1][:, 0].mean() for _, parts in propose(image))
            self.assertEqual(len(centers), 2)
            self.assertLess(centers[0], 60)
            self.assertGreater(centers[1], 100)

    def test_fuselage_without_wings_or_tail_is_insufficient(self):
        gray = np.full((110, 160), 205, "u1")
        self.assertEqual(list(propose(gray)), [])
        cv2.rectangle(gray, (30, 48), (130, 68), 40, -1)
        self.assertEqual(list(propose(gray)), [])

    def test_two_wings_per_parent_in_scene(self):
        from .object_shapes import search
        from .room_rules import Pieces

        a = swept_wings(64)
        gray = np.minimum(np.roll(a, -39, axis=1), np.roll(a, 39, axis=1))
        pieces = Pieces(np.array(gray.shape[1::-1]) * 4)
        self.assertEqual(search(gray, pieces, ["airplane"]), {"airplane": 2})
        self.assertEqual(
            [p.get("parent") for p, _, _ in pieces.rows], [None, 0, 0, None, 3, 3]
        )
        for p, q, _ in pieces.rows:
            if "parent" in p:
                body = pieces.rows[p["parent"]][1]
                self.assertLess(
                    abs(q[:, 0].mean() - body[:, 0].mean()), 0.5 * np.ptp(body[:, 0])
                )

    def test_tail_reaches_body_and_rejects_disconnected_neighbor(self):
        from .aircraft_shape import _rooted

        image = np.zeros((110, 110), "u1")
        image[50:58, 16:93] = 1
        image[38:51, 19:25] = 1
        image[37:46, 28:32] = 1
        tip = np.array([[19, 38], [24, 38], [24, 44], [19, 44]], dtype=float) + 0.5
        fin = _rooted(
            tip, "tail_fin", np.eye(2), np.array([54, 54]), 1.0, 16, 76, image, 54
        )
        self.assertGreaterEqual(fin[:, 1].max(), 50)
        self.assertLess(fin[fin[:, 1] < 46, 0].max(), 28)
        self.assertLess(fin[:, 1].max(), 54)
        self.assertLessEqual(len(fin), 12)
