"""Replay the first seven matched draws using only packed programs and weights."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .program import WEIGHTS, Vocabulary, points, unpack
from .render import ANGLES, view

POLICIES = {
    "random": "Context draw",
    "closest": "Closest field",
    "seam": "Boundary match",
    "attach": "Attachment",
}


def pair(code, model):
    if not isinstance(code, str) or len(code) != 40:
        raise ValueError("Expected a 20-byte program in hexadecimal")
    field = model.decode(unpack(bytes.fromhex(code)))
    # Match the sampler's handling of empty programs. Keep those rows visible.
    xyz = points(field)[0] if field.any() else np.empty((0, 3))
    return [view(xyz, j) for j in (0, 1)]


def sheet(rows, model, path):
    draws = [[pair(row[key], model) for key in POLICIES] for row in rows[:7]]
    if not draws:
        raise ValueError("Expected at least one matched draw")
    # Use one common frame and retain outlying fragments in every panel.
    half = 44
    for row in draws:
        for views in row:
            for _, mask in views:
                y, x = np.nonzero(mask)
                if len(y):
                    extent = np.max(np.abs(np.r_[x, y] - 63.5))
                    half = max(half, min(64, int(np.ceil(extent)) + 3))
    crop = (64 - half, 64 - half, 64 + half, 64 + half)
    size, gap, step = 158, 4, 346
    start, top = 82, 175
    width = start + 3 * step + 2 * size + gap + 26
    footer = top + len(draws) * (size + 12)
    canvas = Image.new("RGB", (width, footer + 71), "#f6f8f7")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, label, pt=16, bold=False, ink="#193337", anchor="lt"):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        pen.text(
            (x, y), label, font=ImageFont.truetype(face, pt), fill=ink, anchor=anchor
        )

    text(26, 22, "Four ways to assemble a 3D shape", 34, True)
    text(
        width - 26,
        32,
        "32 choices   /   20 bytes per program",
        18,
        True,
        "#006759",
        "rt",
    )
    text(
        26,
        76,
        f"First {len(draws)} matched draws in order. Each pair shows one generated shape from two cameras. No input image was supplied.",
        18,
    )
    text(26, 135, "Draw", 15, True)
    for j, title in enumerate(POLICIES.values()):
        left = start + j * step
        text(left + size + gap // 2, 121, title, 21, True, anchor="mt")
        pen.line((left, 156, left + 2 * size + gap, 156), fill="#7ba9a2", width=2)
    for i, row in enumerate(draws):
        y = top + i * (size + 12)
        text(44, y + size // 2, f"{i + 1:02d}", 19, True, "#456964", "mm")
        for j, views in enumerate(row):
            left = start + j * step
            for k, (rgb, mask) in enumerate(views):
                x = left + k * (size + gap)
                tile = (
                    Image.fromarray(rgb)
                    .crop(crop)
                    .resize((size, size), Image.Resampling.BICUBIC)
                )
                canvas.paste(tile, (x, y))
                if not mask.any():
                    text(
                        x + size // 2,
                        y + size // 2,
                        "Empty",
                        15,
                        False,
                        "#4b6267",
                        "mm",
                    )
    pen.line((26, footer + 3, width - 26, footer + 3), fill="#c6d4d1")
    (a, b), (c, d) = ANGLES[:2]
    text(
        26,
        footer + 24,
        f"Camera angles (azimuth, elevation)    Left ({a}°, {b}°)    Right ({c}°, {d}°)",
        16,
    )
    text(
        width - 26,
        footer + 24,
        f"Shared {2 * half} × {2 * half} crop    /    2,048 points per nonempty shape",
        16,
        False,
        "#415e61",
        "rt",
    )
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)


def main():
    rows = json.loads(Path("run/assembly_contact.json").read_text())["rows"]
    with np.load(WEIGHTS, allow_pickle=False) as weights:
        model = Vocabulary(weights, "learned")
    path = Path("cache/assembly/contact.png")
    sheet(rows, model, path)
    print(path)


if __name__ == "__main__":
    main()
