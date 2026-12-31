"""Construct ordinary tabby groups and material surfaces in scene units."""

import math
import zlib

import numpy as np


def rgb(color):
    if isinstance(color, str):
        return list(bytes.fromhex(color))
    return [round(max(0, min(255, x))) for x in color]


def mix(a, b, t):
    return rgb([x * (1 - t) + y * t for x, y in zip(rgb(a), rgb(b), strict=True)])


def ramp(a, b):
    return [y - x for x, y in zip(rgb(a), rgb(b), strict=True)]


def scene():
    return {
        "units": "px at 256 square",
        "groups": {"world": {"pivot": [128, 128]}},
        "surfaces": {},
    }


class Part:
    def __init__(self, p, name, origin=(0, 0), scale=1, mirror=False, parent="world"):
        self.p = p
        self.name = name
        self.x, self.y = origin
        self.s = scale
        self.d = -1 if mirror else 1
        self.n = 0
        assert parent in p["groups"] and name not in p["groups"]
        p["groups"][name] = {
            "parent": parent,
            "pivot": list(origin),
            "turn_deg": 0,
            "shift": [0, 0],
            "scale": 1,
        }

    def pt(self, x, y):
        return [round(self.x + x * self.s * self.d, 3), round(self.y + y * self.s, 3)]

    def shape(
        self,
        pts,
        color,
        *,
        name=None,
        to=None,
        side=False,
        smooth=False,
        grain=0,
        spots=None,
        text=None,
    ):
        self.n += 1
        key = self.name + "_" + (name or f"{self.n:03}")
        surfaces = self.p["surfaces"]
        assert key not in surfaces
        data = {
            "parent": self.name,
            "depth": len(surfaces) + 1,
            "outline": [v for a in pts for v in self.pt(*a)],
            "tilt": to is not None,
        }
        tone = {"base": rgb(color)}
        if to is not None:
            tone["base"] = mix(color, to, 0.5)
            tone["down"] = [0, 0, 0] if side else ramp(color, to)
            tone["across"] = (
                [v * self.d for v in ramp(color, to)] if side else [0, 0, 0]
            )
        if smooth:
            data["smooth"] = True
        if grain:
            data["grain"] = [grain, 0.51, 11, 1.45, zlib.crc32(key.encode())]
        if spots:
            data["light"] = {}
            for k, (x, y, w, h, delta) in spots.items():
                data["light"][k] = [
                    *self.pt(x, y),
                    round(w * self.s, 4),
                    round(h * self.s, 4),
                ]
                tone[k] = delta
        if text:
            data["text"] = text
        data["tone"] = tone
        surfaces[key] = data

    def rect(self, x, y, r, b, color, **style):
        self.shape([(x, y), (r, y), (r, b), (x, b)], color, **style)

    def oval(self, x, y, w, h, color, **style):
        pts = [
            (x + w * math.cos(a), y + h * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)
        ]
        self.shape(pts, color, smooth=True, **style)

    def stroke(self, x, y, u, v, width, color, **style):
        d = math.hypot(u - x, v - y)
        a, b = width * (v - y) / (2 * d), width * (x - u) / (2 * d)
        self.shape(
            [(x + a, y + b), (u + a, v + b), (u - a, v - b), (x - a, y - b)],
            color,
            **style,
        )

    def star(self, x, y, w, h, color):
        self.shape(
            [
                (x - w, y),
                (x - w * 0.2, y - h * 0.2),
                (x, y - h),
                (x + w * 0.2, y - h * 0.2),
                (x + w, y),
                (x + w * 0.2, y + h * 0.2),
                (x, y + h),
                (x - w * 0.2, y + h * 0.2),
            ],
            color,
        )
