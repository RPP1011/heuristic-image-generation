"""Quantized scene coordinates. The renderer has no text, image or encoder access."""

import math
from copy import deepcopy
from functools import lru_cache

import cv2
import numpy as np

from assemblies.relations import dictionary
from codec import encode, render

from .tiles import joined_tiles, tile_grid

SQUARE = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], np.float32)
ORDER = ("x", "y", "angle", "width", "height")


@lru_cache(maxsize=1)
def basis():
    return dictionary().reshape(64, 4, 4), np.load("run/book.npy")


def component(code, x, y, width, height, angle, color, gain=(5, 5, 5), opacity=31):
    return {
        "type": int(code),
        "x": int(x),
        "y": int(y),
        "width": int(width),
        "height": int(height),
        "angle": int(angle),
        "rgb": list(map(int, color)),
        "gain": list(map(int, gain)),
        "opacity": int(opacity),
    }


def body(x, y, parts):
    return {
        "x": int(x),
        "y": int(y),
        "angle": 0,
        "width": 100,
        "height": 100,
        "parts": parts,
    }


def scene(groups, side=192, background=(27, 28, 27)):
    return {
        "side": int(side),
        "background": list(background),
        "shared": {},
        "groups": groups,
    }


def check(a, lo=-4096, hi=4096):
    if type(a) is not int or not lo <= a <= hi:
        raise ValueError(f"Expected integer in {lo}..{hi}")
    return a


def matrix(p):
    a = math.radians(check(p.get("angle", 0)))
    u, v = math.cos(a), math.sin(a)
    w, h = [check(p.get(k, 100), 1, 2048) / 100 for k in ("width", "height")]
    return np.array(
        [
            [u * w, -v * h, check(p.get("x", 0))],
            [v * w, u * h, check(p.get("y", 0))],
            [0, 0, 1],
        ],
        "f",
    )


def corners(group, node, common):
    """Local XY in pixels. Shared offsets and corner displacements in percent."""
    local = matrix(node)
    custom = matrix(common)
    local[:2, :2] *= 100
    custom[:2, 2] /= 100
    quad = SQUARE.copy()
    for src in [node, common]:
        if "warp" in src:
            delta = np.array(
                [[check(c, -100, 100) for c in pair] for pair in src["warp"]]
            )
            if delta.shape != (4, 2):
                raise ValueError("Four pairs of integer displacements required")
            quad += delta / 100
    transform = matrix(group) @ local @ custom
    pts = quad @ transform[:2, :2].T + transform[:2, 2]
    if not cv2.isContourConvex(pts) or cv2.contourArea(pts) < 0.25:
        raise ValueError("Use a convex, non-degenerate quadrilateral")
    return pts


def paint(canvas, group, node, common, bank, layer=None):
    pts = corners(group, node, common)
    x0, y0 = np.floor(pts.min(0)).astype(int).clip(0, len(canvas))
    x1, y1 = np.ceil(pts.max(0)).astype(int).clip(0, len(canvas))
    if x1 <= x0 or y1 <= y0:
        return
    # Pixel-center convention. Project a signed learned motif into its edited quad.
    m = cv2.getPerspectiveTransform(
        4 * SQUARE + 1.5, pts - np.float32([x0 + 0.5, y0 + 0.5])
    )
    code = check(node["type"], 0, 63)
    rgb = np.array([check(v, 0, 31) for v in node["rgb"]], np.float32)
    amp = np.array([check(v, -31, 31) for v in node["gain"]], np.float32)
    tint = np.array(
        [check(v, -31, 31) for v in common.get("tint", [0, 0, 0])], np.float32
    )
    if rgb.shape != amp.shape or rgb.shape != tint.shape or rgb.shape != (3,):
        raise ValueError("Expected three color channels")
    patch = rgb + tint + bank[code, :, :, None] * amp
    a = check(node.get("opacity", 31), 0, 31) / 31
    pixels = cv2.warpPerspective(
        patch,
        m,
        (int(x1 - x0), int(y1 - y0)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # Supersample coverage at four subpixel centers for a sharp boundary.
    doubled = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]]) @ m
    mask = cv2.warpPerspective(
        np.ones((4, 4), "f"),
        doubled,
        (int(2 * (x1 - x0)), int(2 * (y1 - y0))),
        flags=cv2.INTER_NEAREST,
    )
    coverage = cv2.resize(
        mask, (int(x1 - x0), int(y1 - y0)), interpolation=cv2.INTER_AREA
    )
    view = canvas[y0:y1, x0:x1]
    if layer is None:
        view += coverage[..., None] * a * (pixels - view)
    else:
        # The union of subpixel footprints is opaque at a shared boundary.
        block = layer[y0:y1, x0:x1]
        alpha = coverage[..., None] * a
        block[..., :3] += alpha * (pixels - view)
        block[..., 3:] += alpha


def raster(z, *, batch=True):
    n = check(z["side"], 16, 512)
    if n % 4:
        raise ValueError("Side must be divisible by four")
    canvas = np.full((n, n, 3), [check(v, 0, 31) for v in z["background"]], np.float32)
    bank, _ = basis()
    for index, group in enumerate(z["groups"]):
        if index == 1 and "surface" in z:
            from .lighting import apply

            apply(canvas, z)
        if tile_grid(canvas, group, z["shared"], bank):
            continue
        if batch and joined_tiles(canvas, group, z["shared"], bank, SQUARE, matrix):
            continue
        layer = np.zeros((n, n, 4), np.float32) if group.get("join") else None
        for node in group["parts"]:
            paint(
                canvas, group, node, z["shared"].get(str(node["type"]), {}), bank, layer
            )
        if layer is not None:
            canvas += layer[..., :3] / np.maximum(1, layer[..., 3:])
    return np.clip(canvas * 255 / 31, 0, 255)


def readout(canvas, mode=None):
    if mode == "rgb8":
        return canvas.round().astype("uint8")
    _, book = basis()
    grid = encode(canvas[None], book)
    image = render(grid, book)[0].round().astype("uint8")
    if mode == "phase5":
        from quality.restore import apply

        return apply(image)
    if mode is not None:
        raise ValueError("unknown readout")
    return image


def decode(z):
    return readout(raster(z), z.get("readout"))


def edit(z, scope, i, j, **values):
    """Immutable change to a parent, one occurrence, or its shared type transform."""
    out = deepcopy(z)
    group = out["groups"][i]
    if scope == "parent":
        dest = group
    elif scope == "one":
        dest = group["parts"][j]
    elif scope == "type":
        dest = out["shared"].setdefault(str(group["parts"][j]["type"]), {})
    else:
        raise ValueError("unknown scope")
    keys = list(ORDER)
    if scope != "parent":
        keys += ["warp"]
    if scope == "one":
        keys += ["type", "rgb", "gain", "opacity"]
    if scope == "type":
        keys += ["tint"]
    if not set(values) <= set(keys):
        raise ValueError("unknown field for scope")
    dest.update(deepcopy(values))
    return out


def written():
    def arm():
        return [
            component(23, 0, -34, 46, 22, -10, [6, 15, 16], [4, 5, 5]),
            component(4, 0, 30, 36, 28, 12, [28, 13, 4], [3, 6, 2]),
        ]

    return scene([body(50, 96, arm()), body(142, 96, arm())])


def examples():
    z = written()
    return {
        "original": z,
        "translate": edit(z, "one", 0, 0, x=16, y=-20),
        "rotate": edit(z, "one", 0, 0, angle=57),
        "scale": edit(z, "one", 0, 0, width=72, height=36),
        "warp": edit(z, "one", 0, 0, warp=[[30, -60], [0, 0], [20, 25], [-18, 10]]),
        "parent": edit(z, "parent", 0, 0, angle=35, width=80, height=76),
        "shared": edit(z, "type", 0, 0, angle=56, width=135, height=80),
        "shared_warp": edit(
            z, "type", 0, 0, warp=[[18, -70], [-5, 10], [24, 28], [-12, 0]]
        ),
    }
