"""Layer order and ownership of small objects with a measured boundary."""

import unittest

import numpy as np

from .shape_search import insert_families
from .visible_shapes import foreground


class ForegroundTest(unittest.TestCase):
    def test_preserve_families_and_suppress_duplicates(self):
        q = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]])
        size = np.array([160, 120])
        rows = [
            ({"form": "panel"}, q * size, "test"),
            ({"role": "person"}, q * size, "test"),
            ({"role": "person_head", "parent": 1}, q * size * 0.5, "test"),
        ]
        found = [(0.8, [("sports_ball", q * 0.1 + 0.4)], "edge", {"strength": 0.8})]
        under = insert_families(rows, size, found)
        self.assertEqual(under[0][0]["role"], "sports_ball")
        self.assertEqual(under[-1][0]["parent"], 2)
        over = foreground(rows, size, found, trace=True)
        self.assertEqual(
            [p.get("role") for p, _, _ in over],
            [None, "person", "person_head", "sports_ball"],
        )
        self.assertEqual(over[2][0]["parent"], 1)
        np.testing.assert_allclose(over[-1][1], (q * 0.1 + 0.4) * size)
        self.assertEqual(over[-1][2]["rule"], "edge")
        self.assertEqual(over[-1][2]["strength"], 0.8)
        self.assertEqual(over[-1][2]["method"], "RGB rules")
        self.assertIs(foreground(over, size, found), over)
        self.assertIs(foreground(rows, size, []), rows)
        self.assertEqual(len(rows), 3)


class TrimTest(unittest.TestCase):
    def test_shared_window_and_unowned_panel(self):
        from .test_panel_order import part
        from .visible_shapes import behind_trim

        window = part("window", 10, 90, role="window")
        divider = part("divider", 35, 61, role="window_mullion")
        panel = part("panel", 40, 76)
        rows = [
            window,
            divider,
            part("person", 63, 96, role="person"),
            part("head", 60, 75, role="person_head", parent=2),
            panel,
        ]
        placed = behind_trim(rows)
        self.assertEqual(
            [s for _, _, s in placed], ["window", "panel", "divider", "person", "head"]
        )
        self.assertEqual(placed[4][0]["parent"], 3)
        self.assertIs(behind_trim(placed), placed)
        for items in (
            [divider, panel],
            [window, divider, part("bed", 40, 76, role="bed")],
            [window, divider, part("owned", 40, 76, parent=0)],
            [window, divider, panel, part("child", 40, 76, parent=2)],
            [window, divider, part("distant", 55, 145)],
        ):
            self.assertIs(behind_trim(items), items)

    def test_only_matching_frame(self):
        from .test_panel_order import part
        from .visible_shapes import behind_trim

        frame = part("frame", 4, 44, role="picture_frame")
        panel = part("panel", 5, 45)
        self.assertEqual(
            [s for _, _, s in behind_trim([frame, panel])], ["panel", "frame"]
        )
        for start, end in [(8, 20), (2, 82), (22, 61)]:
            items = [frame, part("elsewhere", start, end)]
            self.assertIs(behind_trim(items), items)
