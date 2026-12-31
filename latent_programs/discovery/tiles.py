"""Batch unedited, aligned, opaque 4- and 8-pixel tiles in the shared rasterizer."""

import cv2
import numpy as np

PROJECT = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])


def tile_grid(canvas, group, shared, bank):
    """Return False for anything that needs the general quadrilateral path."""
    side = len(canvas)
    step = 4 if len(group["parts"]) == (side // 4) ** 2 else 8
    width = side // step
    if (
        side % step
        or group.get("join")
        or shared
        or len(group["parts"]) != width * width
    ):
        return False
    if any(
        type(group.get(k, v)) is not int or group.get(k, v) != v
        for k, v in (("angle", 0), ("width", 100), ("height", 100))
    ) or any(
        type(group.get(k)) is not int or group[k] != side // 2 for k in ("x", "y")
    ):
        return False
    codes = []
    colors = []
    gains = []
    for j, n in enumerate(group["parts"]):
        if (
            "warp" in n
            or n.get("angle", 0) != 0
            or n.get("opacity", 31) != 31
            or n["width"] != step
            or n["height"] != step
            or n["x"] != step * (j % width) + step // 2 - side // 2
            or n["y"] != step * (j // width) + step // 2 - side // 2
            or any(
                type(n.get(k, 0)) is not int
                for k in ("angle", "opacity", "width", "height", "x", "y", "type")
            )
            or len(n["rgb"]) != 3
            or len(n["gain"]) != 3
            or any(type(t) is not int for t in (*n["rgb"], *n["gain"]))
        ):
            return False
        codes.append(n["type"])
        colors.append(n["rgb"])
        gains.append(n["gain"])
    c = np.array(colors, "f")
    a = np.array(gains, "f")
    if (
        min(codes) < 0
        or max(codes) > 63
        or c.min() < 0
        or c.max() > 31
        or abs(a).max() > 31
    ):
        return False
    # Interpolate values before composition, matching paint() even at roundoff.
    texture = c[:, None, None, :] + a[:, None, None, :] * bank[codes, :, :, None]
    # Use the same OpenCV call and dimensions for identical float rounding.
    tiles = (
        texture
        if step == 4
        else np.stack(
            [
                cv2.warpPerspective(
                    block,
                    PROJECT,
                    (8, 8),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                for block in texture
            ]
        )
    )
    pixels = (
        tiles.reshape(width, width, step, step, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(side, side, 3)
    )
    canvas += pixels - canvas
    return True


def joined_tiles(canvas, group, shared, bank, square, matrix):
    """Batch transforms of rigid four-pixel cells. Preserve projection and order."""
    nodes = group["parts"]
    if shared or not group.get("join") or not 8 <= len(nodes) <= 16384:
        return False
    if any(
        group.get(k, 100) < 15 or group.get(k, 100) > 300 for k in ("width", "height")
    ):
        return False
    values = []
    for p in nodes:
        if (
            "warp" in p
            or p.get("angle", 0) != 0
            or type(p.get("angle", 0)) is not int
            or p.get("width") != 4
            or type(p["width"]) is not int
            or p.get("height") != 4
            or type(p["height"]) is not int
            or len(p["rgb"]) != 3
            or len(p["gain"]) != 3
        ):
            return False
        row = (
            p.get("x", 0),
            p.get("y", 0),
            p["type"],
            p.get("opacity", 31),
            *p["rgb"],
            *p["gain"],
        )
        if any(type(v) is not int or not -4096 <= v <= 4096 for v in row):
            return False
        values.append(row)
    a = np.array(values, dtype="i4")
    if (
        a[:, 2].min() < 0
        or a[:, 2].max() > 63
        or a[:, 3:7].min() < 0
        or a[:, 3:7].max() > 31
        or abs(a[:, 7:]).max() > 31
    ):
        return False
    local = np.zeros((len(a), 3, 3), "f")
    local[:, 0, 0] = local[:, 1, 1] = 4
    local[:, 2, 2] = 1
    local[:, :2, 2] = a[:, :2]
    transform = matrix(group) @ local
    pts = square @ transform[:, :2, :2].transpose(0, 2, 1) + transform[:, None, :2, 2]
    lower = np.floor(pts.min(1)).astype(int).clip(0, len(canvas))
    upper = np.ceil(pts.max(1)).astype(int).clip(0, len(canvas))
    target = pts - (lower[:, None, :].astype("f") + 0.5)
    patch = a[:, None, None, 4:7].astype("f") + bank[a[:, 2], :, :, None] * a[
        :, None, None, 7:
    ].astype("f")
    source = 4 * square + 1.5
    opacity = (a[:, 3] / 31).astype("f")
    layer = np.zeros((*canvas.shape[:2], 4), "f")
    ones = np.ones((4, 4), "f")
    for start, end, quad, texture, alpha in zip(
        lower, upper, target, patch, opacity, strict=True
    ):
        x, y = start
        right, bottom = end
        w, h = int(right - x), int(bottom - y)
        if w <= 0 or h <= 0:
            continue
        m = cv2.getPerspectiveTransform(source, quad)
        pixels = cv2.warpPerspective(
            texture, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        mask = cv2.warpPerspective(
            ones, PROJECT @ m, (2 * w, 2 * h), flags=cv2.INTER_NEAREST
        )
        coverage = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
        amount = coverage[..., None] * alpha
        block = layer[y:bottom, x:right]
        block[..., :3] += amount * (pixels - canvas[y:bottom, x:right])
        block[..., 3:] += amount
    canvas += layer[..., :3] / np.maximum(1, layer[..., 3:])
    return True
