"""Small authoring helpers. Every drawing command emits regular tabby scene records."""

import math
import random

import numpy as np


def color(c):
    if isinstance(c, str):
        return list(bytes.fromhex(c))
    if np.isscalar(c):
        c = [c] * 3
    return np.round(c, 2).tolist()


def blend(a, b, f):
    return (np.array(color(a)) * (1 - f) + np.array(color(b)) * f).round(1).tolist()


def ring(x, y, w, h, a=0, n=20):
    t = np.arange(n) * math.tau / n
    u = w * np.cos(t)
    v = h * np.sin(t)
    c = math.cos(math.radians(a))
    s = math.sin(math.radians(a))
    return np.column_stack([x + u * c - v * s, y + v * c + u * s])


def rectangle(x, y, r, b):
    return [(x, y), (r, y), (r, b), (x, b)]


class Paint:
    def __init__(self, seed=2024):
        self.seed = seed
        self.r = random.Random(seed)
        self.groups = {"world": {"pivot": [128, 128]}}
        self.surfaces = {}
        self.active = "world"

    def group(self, k, x=128, y=128, parent="world", angle=0):
        assert k not in self.groups and parent in self.groups
        self.groups[k] = {
            "parent": parent,
            "pivot": [x, y],
            "shift": [0, 0],
            "turn_deg": angle,
        }
        self.active = k

    def data(self):
        return {
            "units": "px at 256 square",
            "groups": self.groups,
            "surfaces": self.surfaces,
        }

    def shape(
        self,
        pts,
        c,
        *,
        name=None,
        smooth=False,
        to=None,
        dx=None,
        dy=None,
        rounding=None,
        light=(),
        grain=3,
        text=None,
        group=None,
    ):
        i = len(self.surfaces) + 1
        group = group or self.active
        key = group + "_" + (name or str(i))
        assert key not in self.surfaces
        t = {"base": color(c)}
        obj = {
            "parent": group,
            "depth": i,
            "outline": np.array(pts, dtype=float).ravel().round(3).tolist(),
            "tilt": False,
            "tone": t,
        }
        if smooth:
            obj["smooth"] = True
        if to is not None:
            dy = np.subtract(color(to), color(c))
            t["base"] = blend(c, to, 0.5)
        if (dx is not None) or (dy is not None):
            obj["tilt"] = True
            t["across"] = color(dx if dx is not None else 0)
            t["down"] = color(dy if dy is not None else 0)
        if rounding is not None:
            obj["rounded"] = True
            t["bend_x"], t["bend_y"], t["twist"] = [color(v) for v in rounding]
        if light:
            obj["light"] = {}
            for j, params in enumerate(light):
                *axes, change = params
                k = f"glow_{j}"
                obj["light"][k] = np.asarray(axes).round(3).tolist()
                t[k] = color(change)
        if grain:
            g = [grain, 0.44, 12, 1.25] if np.isscalar(grain) else list(grain)
            obj["grain"] = [*g, self.seed + i * 29]
        if text:
            obj["text"] = {
                "value": text,
                "font": "sans-bold",
                "fit": "stretch",
                "arch": -0.1,
            }
        self.surfaces[key] = obj
        return obj

    def box(self, x, y, r, b, c, **k):
        return self.shape(rectangle(x, y, r, b), c, **k)

    def oval(self, x, y, w, h, c, a=0, **k):
        return self.shape(ring(x, y, w, h, a, 16), c, smooth=True, **k)

    def soft(self, pts, c, **k):
        return self.shape(pts, c, smooth=True, **k)

    def line(self, pts, width, c, *, taper=0, **k):
        """Bezier centerline with controlled tip widths, material and group."""
        coords = np.asarray(pts, dtype=float).reshape(-1, 2)
        n = len(coords)
        t = np.linspace(0, 1, 12 if n > 2 else 2)[:, None]
        v = sum(
            math.comb(n - 1, j) * (1 - t) ** (n - 1 - j) * t**j * p
            for j, p in enumerate(coords)
        )
        side = np.gradient(v, axis=0)[:, ::-1] * [-1, 1]
        side = side / np.maximum(0.001, np.linalg.norm(side, axis=1, keepdims=True))
        if isinstance(width, tuple):
            size = width[0] * (1 - t) + width[1] * t
        else:
            size = width
        offset = 0.5 * side * size * (1 - taper + taper * np.sin(t * math.pi))
        return self.shape(np.vstack([v + offset, (v - offset)[::-1]]), c, **k)
