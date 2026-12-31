"""Short authoring helpers for the unchanged scene program format."""

import math

import numpy as np


def oval(x, y, a, b, angle=0):
    t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    h = math.radians(angle)
    c, s = math.cos(h), math.sin(h)
    return (
        np.stack(
            [
                x + a * np.cos(t) * c - b * np.sin(t) * s,
                y + b * np.sin(t) * c + a * np.cos(t) * s,
            ],
            1,
        )
        .round(2)
        .ravel()
        .tolist()
    )


def box(x, y, r, b):
    return [x, y, r, y, r, b, x, b]


class Layout:
    def __init__(self):
        self.p = {"units": "px at 256 square", "groups": {}, "surfaces": {}}
        self.group("world", 128, 128, None)
        self.detail = {}
        self.attachments = {}

    def group(self, k, x, y, parent="world"):
        assert k not in self.p["groups"]
        self.p["groups"][k] = {
            "pivot": [x, y],
            "parent": parent,
            "shift": [0, 0],
            "turn_deg": 0,
            "scale": 1,
        }

    def surface(
        self,
        k,
        g,
        outline,
        grain=0,
        *,
        smooth=False,
        lights=None,
        marks=None,
        details=0,
        threshold=25,
        rounded=True,
        shadow=None,
    ):
        s = self.p["surfaces"]
        assert k not in s and g in self.p["groups"]
        o = s[k] = {
            "parent": g,
            "depth": len(s) + 1,
            "outline": outline,
            "rounded": rounded,
        }
        if smooth:
            o["smooth"] = True
        if grain:
            opts = grain if isinstance(grain, list) else [grain, 1, 0, 1.2]
            o["grain"] = [*opts, 17 + len(s) * 97]
        if lights:
            o["light"] = lights
        if marks:
            o["marks"] = marks
        if shadow:
            o["shadow_from"] = shadow
        if details:
            self.detail[k] = (details, threshold)
