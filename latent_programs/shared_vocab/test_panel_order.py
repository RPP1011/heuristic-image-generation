"""Depth controls with deliberately reordered or disconnected pieces."""

import unittest

import numpy as np

from .panel_order import order


def part(name, start, end, **kw):
    polygon = np.array([[start, start], [end, start], [end, end], [start, end]], "f")
    return ({"form": "panel", **kw}, polygon, name)


class PanelTests(unittest.TestCase):
    def test_whole_object_preserves_sibling_and_child_order(self):
        rows = [
            part("other", 0, 35, role="tv"),
            part("body", 30, 64, role="bowl"),
            part("rim", 30, 62, role="bowl_rim", parent=1),
            part("detail", 35, 44, parent=2),
            part("frame", 20, 80),
        ]
        seen = order(rows)
        self.assertEqual(
            [r[2] for r in seen], ["other", "frame", "body", "rim", "detail"]
        )
        self.assertEqual(
            [a.get("parent") for a, _, _ in seen], [None, None, None, 2, 3]
        )
        self.assertIs(order(seen), seen)
        self.assertEqual(rows[-2][0]["parent"], 2)

    def test_abstain_on_partial_support_names_or_frames_with_children(self):
        root = part("person", 30, 64, role="person")
        frame = part("frame", 20, 80)
        for rows in [
            [root, part("head", 12, 31, parent=0), frame],
            [
                root,
                part("head", 22, 31, parent=0),
                part("ear", 18, 24, parent=1),
                frame,
            ],
            [root, part("wall", 20, 80, role="wall")],
            [root, part("child", 20, 80, parent=0)],
            [root, frame, part("owned", 30, 52, parent=1)],
            [part("surface", 22, 76, role="dining_table"), frame],
            [part("mark", 36, 43, role="person"), frame],
        ]:
            self.assertIs(order(rows), rows)

    def test_corner_cut_out(self):
        root = part("body", 22, 64, role="person")
        frame = part("frame", 20, 80)
        frame[1][0] = [28, 28]
        rows = [root, frame]
        self.assertIs(order(rows), rows)

    def test_only_measured_lettering_displaces_foliage(self):
        from .wayside_shape import RULE

        sign, q, _ = part("sign", 5, 20, role="stop_sign")
        leaf = part("leaf", 10, 45, role="canopy")
        for evidence in [RULE, {"rule": RULE}]:
            marked = (sign, q, evidence)
            rows = [marked, part("person", 0, 15, role="person"), leaf]
            self.assertEqual(
                [a.get("role") for a, _, _ in order(rows)],
                ["canopy", "stop_sign", "person"],
            )
            for occluder in (
                part("tree", 16, 45, role="canopy"),
                part("car", 3, 25, role="car"),
            ):
                same = [marked, occluder]
                self.assertIs(order(same), same)
        unmeasured = [(sign, q, "another rule"), leaf]
        self.assertIs(order(unmeasured), unmeasured)

    def test_visibility_is_scale_independent(self):
        for factor in [1, 4]:
            for extent, visible in [(14, False), (18, True)]:
                rows = [
                    part("object", 8 * factor, (8 + extent) * factor, role="tv"),
                    part("panel", 0, 80 * factor),
                ]
                self.assertEqual(
                    order(rows, (160 * factor, 120 * factor))[0][-1] == "panel", visible
                )
