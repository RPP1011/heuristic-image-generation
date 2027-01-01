"""Controls for multi-scale signal arbitration, screen supports and review counts."""

import unittest

import numpy as np

from .audit_transit import compare
from .pedestal_shape import support
from .produce_shape import attrs
from .room_rules import Pieces
from .signal_shape import finer, supplement


def signal(center, score):
    left = center - 0.025
    body = np.array(
        [[left, 0.2], [left + 0.05, 0.2], [left + 0.05, 0.35], [left, 0.35]]
    )
    visor = np.array(
        [[left, 0.21], [left - 0.02, 0.21], [left - 0.02, 0.24], [left, 0.24]]
    )
    return score, [("traffic_light", body), ("signal_visor", visor)]


class TransitTest(unittest.TestCase):
    def test_weak_singleton_and_double_count(self):
        items = Pieces(np.array([640, 480]))
        self.assertEqual(supplement(items, [signal(0.2, 0.35)]), 0)
        self.assertEqual(
            supplement(
                items, [signal(0.2, 0.8), signal(0.205, 0.7), signal(0.45, 0.4)]
            ),
            2,
        )
        self.assertEqual(
            supplement(items, [signal(0.198, 0.91), signal(0.447, 0.82)]), 0
        )
        self.assertEqual(
            [p.get("parent") for p, _, _ in items.rows], [None, 0, None, 2]
        )
        self.assertEqual(supplement(items, [signal(0.7, 0.5)]), 1)
        self.assertEqual(items.rows[-1][0]["parent"], 4)
        self.assertFalse(list(finer(np.zeros((160, 160, 3), "u1"))))

    def test_capped_scene_cannot_take_half_a_family(self):
        items = Pieces(np.array([640, 480]))
        items.rows = [({}, None, {})] * 95
        self.assertEqual(supplement(items, [signal(0.5, 0.7)]), 0)
        self.assertEqual(len(items.rows), 95)

    def test_signal_survey_uses_full_extent(self):
        rows = [
            ({"role": r, **({"parent": 0} if j else {})}, q * 100, "test")
            for j, (r, q) in enumerate(signal(0.3, 0.7)[1])
        ]
        counts, pairs = compare(rows, "traffic_light", [[25.5, 20, 32.5, 35, 1]] * 2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][2], 1)
        self.assertEqual(counts["equal_nonzero_counts"], 1)
        self.assertEqual(counts["reviewed_visors"], 2)

    def test_no_support_from_shelf_or_post_alone(self):
        case = np.array([[30, 20], [130, 20], [130, 65], [30, 65]], "f")
        for value in (40, 180):
            for mode in ("plate", "shelf", "post", "absent", "stripe"):
                g = np.full((120, 160), 115, "u1")
                if mode != "absent":
                    g[65:82, 73:87] = value
                if mode == "stripe":
                    g[80:, 73:87] = value
                if mode in ("plate", "absent"):
                    g[82:87, 56:104] = value
                if mode == "shelf":
                    g[82:87, :] = value
                with self.subTest(value=value, mode=mode):
                    self.assertEqual(support(g, case) is not None, mode == "plate")

    def test_dense_ray_sampling(self):
        # 2,000 candidates times 17 radii exceeded OpenCV's row limit.
        g = np.full((240, 320), 127, "u1")
        rows = np.tile([73, 80, 15, 5], (2000, 1)).astype("f")
        values = attrs(g, rows)
        self.assertEqual(len(values), len(rows))
