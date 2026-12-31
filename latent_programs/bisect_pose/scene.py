"""Two routes into exactly the same quantized scene representation."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from claims import generate
from discovery.geometry import body, component, scene
from pigments.generate import apply, paint, swatches

ROOT = Path("run/bisect_pose")
CACHE = Path("cache/bisect_pose")
PRIMARY = "airplane"
SEED = 1049
LEVELS = ("setting", "placement", "template", "color")
PIGMENTS = ((221, 40, 34), (24, 85, 220))
PARENTS = ("x", "y", "width", "height", "angle")


def prompt(w):
    return f"a red {w} above a blue {w}"


def origin(state):
    core = np.argwhere(state[..., 7] >= 16)
    return (2 * (core.min(0) + core.max(0) + 1))[::-1]


def instance(state, bindings):
    """Write the grid directly. No appearance jitter, random pose, or layout call."""
    x0, y0 = origin(state)
    active = state[..., 7] > 0
    parts = [
        component(
            cell[0],
            4 * x + 2 - x0,
            4 * y + 2 - y0,
            4,
            4,
            0,
            cell[1:4],
            cell[4:7],
            cell[7],
        )
        for (y, x), cell in zip(np.argwhere(active), state[active], strict=True)
    ]
    g = body(0, 0, parts)
    g.update(join=True, regions=bindings[active].tolist())
    return g


@lru_cache(maxsize=1)
def sky():
    # A vertical ramp in existing scene coordinates, no image input.
    cells = []
    for y, x in np.ndindex(32, 32):
        rgb = np.rint(np.array([16, 23, 29]) + (y / 31) * np.array([12, 6, 1])).astype(
            int
        )
        cells.append(component(0, x * 8 - 124, y * 8 - 124, 8, 8, 0, rgb, [0] * 3))
    return body(128, 128, cells)


def direct_layout(g, i):
    xy = np.array([[p["x"], p["y"]] for p in g["parts"] if p["opacity"] >= 16])
    w, h = np.ptp(xy, axis=0) + 4
    scale = int(min(21600 / w, 9400 / h, 260))
    g.update(x=128, y=[69, 187][i], width=scale, height=scale, angle=0)


def direct_color(g, i):
    # Explicit pigments applied to the stored brightness field. No noun test.
    base = np.array([p["rgb"] for p in g["parts"]], float)
    gray = base @ [0.25, 0.60, 0.15]
    middle = np.median(gray)
    delta = (gray - middle)[:, None]
    shade = np.clip(1 + delta / 18, 0.18, 1.14)
    tint = np.clip((delta - 4) / 18, 0, 0.54)
    color = np.array(PIGMENTS[i]) * shade
    out = np.rint((color * (1 - tint) + 255 * tint) * 31 / 255).clip(0, 31).astype(int)
    for p, c in zip(g["parts"], out, strict=True):
        p["rgb"] = c.tolist()


def planted(word):
    state, _, ids = generate.vocabulary()[word][0]
    groups = [instance(state, ids) for _ in range(2)]
    for i, g in enumerate(groups):
        direct_layout(g, i)
        direct_color(g, i)
    return scene([deepcopy(sky()), *groups], 256)


def uncolored(word, seed):
    return generate.plan(f"{word} above {word}", seed)


def mixed(word, ordinary, code):
    context, placement, template, color = map(int, code)
    z = deepcopy(ordinary)
    if context:
        z["groups"][0] = deepcopy(sky())
    for i in range(2):
        g = z["groups"][i + 1]
        if template:
            state, _, ids = generate.vocabulary()[word][0]
            replacement = instance(state, ids)
            replacement.update({k: g[k] for k in PARENTS})
            g = z["groups"][i + 1] = replacement
        if placement:
            direct_layout(g, i)
        if color:
            direct_color(g, i)
    if not color:
        apply(z, [(word, "red"), (word, "blue")])
    return z


def color_test(word, ordinary, swatch, whole):
    z = deepcopy(ordinary)
    for i, (g, name) in enumerate(zip(z["groups"][1:], ["red", "blue"], strict=True)):
        rgb = PIGMENTS[i] if swatch else swatches()[word][name]["rgb"]
        assert rgb is not None
        paint(g, rgb, whole=whole)
    return z
