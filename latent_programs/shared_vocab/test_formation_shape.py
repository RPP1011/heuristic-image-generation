"""Object competition and attachment checks independent of COCO photographs."""

import unittest

import cv2 as cv
import numpy as np

from . import flight_shape
from .shape_search import insert_families


def silhouettes(items, angle=0, radius=23, kind="airplane", seed=710):
    g = np.full((480, 640), 175, "u1")
    g[338:] = np.random.default_rng(seed).integers(16, 163, (142, 640), dtype="u1")
    a = np.deg2rad(angle)
    t = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    for x, y in items:
        pt = (x, y)
        if kind == "airplane":
            q = [
                [-0.98, -0.3],
                [-0.83, -0.31],
                [-0.72, -0.066],
                [-0.14, -0.095],
                [0.02, -1],
                [0.28, -1],
                [0.32, -0.12],
                [0.88, -0.075],
                [1, 0],
            ]
            q += [[u, -v] for u, v in q[-2::-1]]
        elif kind == "diamond":
            q = [[-1, 0], [0, -0.73], [1, 0], [0, 0.73]]
        elif kind == "cross":
            q = [
                [-1, -0.14],
                [-0.14, -0.14],
                [-0.14, -1],
                [0.14, -1],
                [0.14, -0.14],
                [1, -0.14],
                [1, 0.14],
                [0.14, 0.14],
                [0.14, 1],
                [-0.14, 1],
                [-0.14, 0.14],
                [-1, 0.14],
            ]
        elif kind == "disk":
            cv.circle(g, (x, y), radius, 40, -1)
            continue
        elif kind == "rectangle":
            q = [[-1, -0.77], [-1, 0.77], [1, 0.77], [1, -0.77]]
        elif kind == "star":
            dt = np.arange(10) * np.pi / 5
            q = np.c_[np.cos(dt), np.sin(dt)] * np.tile([1, 0.4], 5)[:, None]
        cv.fillPoly(g, [np.rint(pt + np.array(q) * radius @ t).astype("i4")], 40)
    return cv.resize(g, (160, 120), interpolation=cv.INTER_AREA), cv.cvtColor(
        g, cv.COLOR_GRAY2RGB
    )


class FormationTest(unittest.TestCase):
    def test_parallel_frames(self):
        centers = [(142, 141), (349, 100), (501, 232)]
        for angle in (0, 30, 90, 165):
            gray, image = silhouettes(centers, angle=angle)
            detections = flight_shape.detect(gray, image)
            self.assertEqual(len(detections), 3)
            for score, parts, rule, info in detections:
                self.assertEqual(
                    [n for n, q in parts],
                    ["airplane", "aircraft_wing", "aircraft_wing"],
                )
                self.assertGreaterEqual(score, 0.71)
                self.assertGreater(info["similar_neighbors"], 0)
                for _, q in parts:
                    self.assertTrue(3 <= len(q) <= 12)
                    self.assertTrue(np.all((q > 0) & (q < 1)))
        gray, image = silhouettes(centers[:1])
        self.assertFalse(
            any(
                d[2] == flight_shape.FORMATION for d in flight_shape.detect(gray, image)
            )
        )

    def test_regular_shapes(self):
        for angle in [0, 45, 90]:
            for kind in ["star", "rectangle", "disk", "cross", "diamond"]:
                gray, image = silhouettes(
                    [(142, 141), (349, 100), (501, 232)], angle=angle, kind=kind
                )
                roles = [d[1][0][0] for d in flight_shape.detect(gray, image)]
                self.assertEqual(
                    roles, ["kite"] * 3 if kind == "diamond" else [], (angle, kind)
                )

    def test_insert_preserves_ownership(self):
        frame = silhouettes([(142, 141), (349, 100)], angle=30)
        detections = flight_shape.detect(*frame)
        self.assertEqual(len(detections), 2)
        size = np.array([160, 120])
        q = np.array([[2, 80], [5, 80], [4, 90]])
        old = [
            ({"role": "person", "form": "fabric"}, q, "old"),
            ({"role": "person_head", "form": "skin", "parent": 0}, q, "old"),
        ]
        rows = insert_families(old, size, detections, trace=True)
        self.assertEqual(
            [v.get("parent") for v, q, c in rows], [None, 0, 0, None, 3, 3, None, 6]
        )
        self.assertEqual(old[1][0]["parent"], 0)
        self.assertIs(insert_families(rows, size, detections), rows)
        full = old[:1] * 94
        self.assertIs(insert_families(full, size, detections), full)
