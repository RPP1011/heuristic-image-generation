"""Assign surface IDs to glyphs projected onto a four-corner text frame."""

from functools import lru_cache
from pathlib import Path
from unicodedata import normalize

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).with_name("fonts")
FACES = {"sans": "OpenSans-Regular.ttf", "sans-bold": "OpenSans-Bold.ttf"}


@lru_cache(maxsize=1)
def _supported():
    return {
        chr(int(code, 16)) for code in (FONTS / "codepoints.txt").read_text().split()
    } | {"\n"}


def _glyphs(value, face, align):
    """Rasterize coverage only. The ordinary surface model supplies all color."""
    if not isinstance(value, str):
        raise TypeError("text.value must be a string")
    value = normalize("NFC", value)
    if len(value) > 512 or value.count("\n") >= 16:
        raise ValueError("Text is limited to 512 characters and 16 lines per surface")
    if face not in FACES or align not in ("left", "center", "right"):
        raise ValueError("Use sans or sans-bold and left, center or right alignment")
    missing = set(value) - _supported()
    if missing:
        raise ValueError(f"Unsupported text character U+{ord(min(missing)):04X}")
    if not value.strip():
        return None

    # Use the same metrics at every scene resolution. Bound the working mask
    # independently of zoom and keep its dimensions within OpenCV's limits.
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    size = 512
    while True:
        font = ImageFont.truetype(
            str(FONTS / FACES[face]), size, layout_engine=ImageFont.Layout.BASIC
        )
        options = {"font": font, "align": align, "spacing": round(0.20 * size)}
        left, top, right, bottom = draw.multiline_textbbox((0, 0), value, **options)
        w, h = int(np.ceil(right - left)), int(np.ceil(bottom - top))
        if w <= 30000 and w * h <= 8_000_000:
            break
        size //= 2
    if w <= 0 or h <= 0:
        return None
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).multiline_text((-left, -top), value, fill=255, **options)
    return np.asarray(mask)


def write_ids(ids, index, frame, text):
    """Project a line or block of type, preserving the holes in letters."""
    if not isinstance(text, dict) or "value" not in text:
        raise ValueError("Expected a text object with a value")
    unknown = set(text) - {"value", "font", "align", "fit", "arch"}
    if unknown:
        raise ValueError(f"Unknown text fields: {sorted(unknown)}")
    frame = np.asarray(frame, np.float32)
    if (
        frame.shape != (4, 2)
        or not np.isfinite(frame).all()
        or not cv2.isContourConvex(frame)
        or cv2.contourArea(frame, oriented=True) <= 0
    ):
        raise ValueError("Text needs a clockwise convex frame starting at the top left")
    align = text.get("align", "center")
    fit = text.get("fit", "contain")
    arch = text.get("arch", 0)
    if (
        fit not in ("contain", "stretch")
        or not isinstance(arch, (int, float))
        or not -1 < arch < 1
    ):
        raise ValueError("Use contain or stretch and an arch strictly between -1 and 1")
    mask = _glyphs(text["value"], text.get("font", "sans"), align)
    if mask is None:
        return

    # Project output sample centers back into the unit square of the frame.
    x0, y0 = np.maximum(np.floor(frame.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(frame.max(0)).astype(int) + 1, ids.shape[::-1])
    if x1 <= x0 or y1 <= y0:
        return
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    inverse = cv2.getPerspectiveTransform(frame, unit)
    y, x = np.mgrid[y0:y1, x0:x1].astype("f")
    u, v = cv2.perspectiveTransform(np.stack([x, y], axis=2), inverse).transpose(
        2, 0, 1
    )

    h, w = mask.shape
    width, height = 1.0, 1.0 - abs(arch)
    if fit == "contain":
        a, b, c, d = np.linalg.norm(frame - np.roll(frame, 1, axis=0), axis=1)
        ratio = (w / h) * (a + c) / (b + d)
        width = min(1.0, height * ratio)
        height = min(height, 1.0 / ratio)
    left = (1 - width) * {"left": 0, "center": 0.5, "right": 1}[align]
    u = (u - left) / width
    # Reserve space for the rise so all glyphs stay inside the frame.
    top = (1 - height - abs(arch)) / 2 + max(0, -arch) + arch * (2 * u - 1) ** 2
    v = (v - top) / height
    ink = cv2.remap(mask, u * w - 0.5, v * h - 0.5, cv2.INTER_LINEAR)
    ids[y0:y1, x0:x1][ink >= 128] = index
