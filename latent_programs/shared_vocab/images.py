"""Load oriented RGB images and map them into scene coordinates."""

import cv2
import numpy as np
from PIL import Image, ImageOps

SIDE = 256


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def frame(rgb):
    h, w, _ = rgb.shape
    f = SIDE / max(w, h)
    w, h = max(1, round(w * f)), max(1, round(h * f))
    return cv2.resize(
        rgb, (max(w, 1), max(h, 1)), interpolation=cv2.INTER_AREA
    ), np.array([(SIDE - w) / 2, (SIDE - h) / 2])


def box(mask):
    y, x = np.nonzero(mask)
    if len(x) == 0:
        return None
    return int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)


def framed_scene(rgb, mask):
    """A thin uniform frame can surround a full photograph.

    Look for a nearly rectangular foreground reaching all four sides, with
    edges spread across its interior. Keep isolated silhouettes and flat
    rectangular patches on the ordinary plain-background path.
    """
    h, w = mask.shape
    if min(h, w) < 36 or mask.mean() < 0.65:
        return False
    x, y, r, b = box(mask)
    if max(x / w, y / h, 1 - r / w, 1 - b / h) > 0.12:
        return False
    patch = mask[y:b, x:r]
    if patch.mean() < 0.85:
        return False
    tiles = cv2.resize(patch.astype("f"), (6, 6), interpolation=cv2.INTER_AREA)
    corners = tiles[[0, 0, -1, -1], [0, -1, 0, -1]]
    if np.count_nonzero(corners >= 0.5) < 3:
        return False
    gray = cv2.cvtColor(rgb[y:b, x:r], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.7), 40, 100)
    fractions = cv2.resize(
        (edges > 0).astype("f"), (6, 6), interpolation=cv2.INTER_AREA
    )
    return bool(np.count_nonzero(fractions[1:-1, 1:-1] > 0.025) >= 8)
