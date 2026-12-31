"""Display the same first camera across methods and the four-camera averages."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("cache/stills")
NAMES = {
    "USB": "USB drive",
    "blade": "Utility knife",
    "foldchair": "Folding chair",
    "fridge": "Refrigerator",
    "oven": "Oven",
    "scissor": "Scissors",
    "stapler": "Stapler",
    "washer": "Washer",
}
INK = "#182b3c"
MUTED = "#546677"
GRID = "#dce3e6"
TEAL = "#006b62"
METHODS = {
    "old": ("Soft", "#6a7893"),
    "front": ("Depth-weighted", "#af5115"),
    "surface": ("Surface", TEAL),
}
COLUMNS = {**METHODS, "tint": ("Part recolored", "#a42164"), "ref": ("Reference", INK)}


@lru_cache
def font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def text(draw, x, y, value, size=19, fill=INK, bold=False, anchor="lm"):
    draw.text((x, y), value, font=font(size, bold), fill=fill, anchor=anchor)


def name(row):
    return NAMES[row["name"].split("_")[0]]


def crops(row):
    with np.load(ROOT / f"{row['name']}_0.npz") as arrays:
        images = [arrays[k] for k in COLUMNS]
    y, x = np.nonzero(np.any(np.stack(images) != 232, axis=(0, 3)))
    # Only remove empty margins. Enlarge each original pixel to a 2 × 2 square.
    x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
    return [
        Image.fromarray(im[y0:y1, x0:x1]).resize(
            (2 * (x1 - x0), 2 * (y1 - y0)), Image.Resampling.NEAREST
        )
        for im in images
    ]


def comparison(rows):
    panels = [crops(row) for row in rows]
    heights = [max(82, group[0].height + 28) for group in panels]
    left, step, gap = 208, 262, 10
    width = left + 5 * step + 22
    canvas = Image.new(
        "RGB", (width, 186 + sum(heights) + len(rows) * gap + 25), "white"
    )
    d = ImageDraw.Draw(canvas)
    text(d, 32, 40, "One pose, three renderers and a part edit", 36, INK, True)
    text(
        d,
        32,
        89,
        "First test camera for each object. The fourth column recolors the inferred moving part in the surface rendering.",
        22,
        MUTED,
    )
    text(d, 32, 148, "Object", 21, INK, True)
    for col, (title, color) in enumerate(COLUMNS.values()):
        x = left + col * step
        text(d, x + (step - gap) // 2, 148, title, 21, color, True, "mm")
        d.rectangle((x, 173, x + step - gap - 1, 176), fill=color)
    y = 186
    for row, group, h in zip(rows, panels, heights, strict=True):
        text(d, 32, y + h // 2, name(row), 21, INK, True)
        for col, im in enumerate(group):
            x = left + col * step
            d.rectangle((x, y, x + step - gap - 1, y + h - 1), fill=(232, 232, 232))
            canvas.paste(
                im, (x + (step - gap - im.width) // 2, y + (h - im.height) // 2)
            )
        y += h + gap
    return canvas


def chart(report):
    rows = report["objects"]
    canvas = Image.new("RGB", (1192, 660), "white")
    d = ImageDraw.Draw(canvas)
    text(d, 32, 39, "Rendering error by object", 32, INK, True)
    text(
        d,
        32,
        85,
        "Full-frame RGB error per foreground pixel, averaged over four cameras. Lower is better.",
        20,
        MUTED,
    )
    left, right = 226, 770
    columns = [840, 983, 1128]

    def scale(value):
        return round(left + (right - left) * value / 120)

    for tick in range(0, 121, 30):
        x = scale(tick)
        text(d, x, 139, str(tick), 17, MUTED, anchor="mm")
        d.line((x, 162, x, 570), fill=GRID)
    text(d, 32, 139, "Object", 18, INK, True)
    for x, (label, color) in zip(columns, METHODS.values(), strict=True):
        text(d, x, 139, label, 17, color, True, "mm")
    d.line((32, 162, 1160, 162), fill=GRID, width=2)
    d.rectangle((24, 575, 1168, 636), fill="#edf5f4")
    for i, row in enumerate([*rows, {"scores": report["means"]}]):
        avg = i == len(rows)
        y = 605 if avg else 188 + 51 * i
        label = "Mean" if avg else name(row)
        text(d, 32, y, label, 20, INK, avg)
        vals = [row["scores"][k]["area_mae"] for k in METHODS]
        d.line((scale(min(vals)), y, scale(max(vals)), y), fill="#abb9c1", width=2)
        offsets = [0] * 3
        for a, b in ((0, 1), (1, 2), (0, 2)):
            if abs(scale(vals[a]) - scale(vals[b])) < 21:
                offsets[a], offsets[b] = -10, 10
        for j, (x, (_, color), v) in enumerate(
            zip(columns, METHODS.values(), vals, strict=True)
        ):
            u = scale(v)
            mid = y + offsets[j]
            r = 7
            if j == 0:
                d.ellipse((u - r, mid - r, u + r, mid + r), fill=color)
            elif j == 1:
                d.rectangle((u - r, mid - r, u + r, mid + r), fill=color)
            else:
                d.polygon(
                    [
                        (u, mid - r - 3),
                        (u + r + 3, mid),
                        (u, mid + r + 3),
                        (u - r - 3, mid),
                    ],
                    fill=color,
                    outline="white",
                )
            text(d, x, y, f"{v:.1f}", 20, color, avg or v == min(vals), "mm")
    return canvas


if __name__ == "__main__":
    data = json.loads(Path("run/stills_surface.json").read_text())["test"]
    comparison(data["objects"]).save(ROOT / "comparison.png", optimize=True)
    chart(data).save(Path(__file__).with_name("results.png"), optimize=True)
