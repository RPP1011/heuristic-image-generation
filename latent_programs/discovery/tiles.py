"""Batch unedited, aligned, opaque 8-pixel tiles in the shared rasterizer."""

import cv2
import numpy as np

PROJECT = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])


def tile_grid(canvas, group, shared, bank):
    """Return False for anything that needs the general quadrilateral path."""
    side = len(canvas)
    width = side // 8
    if side % 8 or group.get("join") or shared or len(group["parts"]) != width * width:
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
            or n["width"] != 8
            or n["height"] != 8
            or n["x"] != 8 * (j % width) + 4 - side // 2
            or n["y"] != 8 * (j // width) + 4 - side // 2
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
    tiles = np.stack(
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
    pixels = (
        tiles.reshape(width, width, 8, 8, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(side, side, 3)
    )
    canvas += pixels - canvas
    return True
