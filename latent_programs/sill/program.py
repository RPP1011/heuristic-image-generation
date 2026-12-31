"""A line with an attached cross section. The renderer sees only tokens."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode
from confluence.code import book, decode


def coordinates(axis, x, y):
    cx, cy = axis["center_px"]
    t = (x - cx) / axis["span_px"]
    scale = np.maximum(0.35, 1 + t * axis["width_change"])
    offset = (y - cy - (x - cx) * axis["slope"]) / scale
    return t, offset


def basis(d, knots):
    """Linear interpolation between adjacent control points."""
    if not np.all(np.diff(knots) > 0):
        raise ValueError("Section offsets must increase")
    identity = np.eye(len(knots))
    return np.stack([np.interp(d, knots, v) for v in identity], axis=-1)


def falloff(x, start, stop, soft):
    return np.clip(np.minimum(x - start, stop - x) / soft, 0, 1)


def field(p):
    y, x = np.indices((256, 256), dtype=float) + 0.5
    t, d = coordinates(p["axis"], x, y)
    stops = p["section"]
    weights = basis(d, [s["offset_px"] for s in stops])
    color = np.array([s["rgb"] for s in stops], float)
    drift = np.array([s.get("rgb_change", [0, 0, 0]) for s in stops], float)
    signal = weights @ color + t[..., None] * (weights @ drift)
    if "shade" in p:
        light = p["shade"]
        bind = np.array([s["name"] in light["on"] for s in stops], dtype=float)
        origin = p["axis"]["center_px"][0]
        amount = falloff(x - origin, *light["interval_px"], light["transition_px"])
        signal -= (light["drop"] * amount * (weights @ bind))[..., None]
    return signal.clip(0, 255)


def compile_scene(p):
    # One set of RGB moments and contrasts for all 4096 cells, with no
    # access to the fitted image or any previously decoded state.
    return {"tokens": encode(field(p)[None], book())[0].tolist()}


def render(p):
    return decode(compile_scene(p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("out", type=Path)
    o = parser.parse_args()
    Image.fromarray(render(json.loads(o.program.read_text()))).save(o.out)


if __name__ == "__main__":
    main()
