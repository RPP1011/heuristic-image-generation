"""Profile shading and target tint on training regions. No evaluator or prompts."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from codec import render
from regions import material, palette
from regions.model import RegionModel

# Cover varied hue and brightness without a prompt-conditioned color choice.
COLORS = ("amber", "teal", "navy", "ivory", "gray", "magenta", "olive", "crimson")


def errors(src, grid, alpha, target):
    weights = np.array([0.299, 0.587, 0.114])
    loss = 0
    mass = 0
    y0 = src[..., :3] @ weights
    y1 = grid[..., :3] @ weights
    for ax in (0, 1):
        a = alpha.swapaxes(0, ax)
        edge_weight = np.minimum(a[1:], a[:-1])
        loss += (edge_weight * np.abs(np.diff(y1 - y0, axis=ax).swapaxes(0, ax))).sum()
        mass += edge_weight.sum()
    mean = (grid[..., :3] * alpha[..., None]).sum((0, 1)) / alpha.sum()
    return float(loss / max(1, mass)), float(
        np.abs(mean - palette.PALETTE[target]).mean()
    )


def main():
    model = RegionModel()
    methods = {"original": palette.recolor, "local": material.recolor}
    results = []
    for label, options in model.classes.items():
        for item in options:
            idx = item["annotation"]
            src = model.bank[f"c{idx}"]
            h, w = src.shape[:2]
            alpha = (
                np.unpackbits(model.bank[f"m{idx}"]).reshape(h, 4, w, 4).mean((1, 3))
            )
            for color in COLORS:
                row = {"label": label, "annotation": idx, "color": color}
                for name, func in methods.items():
                    dst = func(src, alpha, color)
                    assert np.array_equal(src[..., 3:], dst[..., 3:])
                    assert np.array_equal(src[alpha == 0], dst[alpha == 0])
                    row[name] = errors(src, dst, alpha, color)
                results.append(row)
    stats = {"n": len(results), "colors": {}}
    for color in (*COLORS, "all"):
        rows = [r for r in results if r["color"] == color or color == "all"]
        stats["colors"][color] = {
            name: np.mean([r[name] for r in rows], axis=0).tolist() for name in methods
        }
    print(stats["colors"]["all"])
    Path("cache/material.json").write_text(json.dumps(results))
    Path("cache/material_summary.json").write_text(json.dumps(stats, indent=2) + "\n")


def comparison():
    model = RegionModel()
    pairs = [
        ("bird", "amber"),
        ("car", "navy"),
        ("vase", "teal"),
        ("zebra", "magenta"),
        ("cat", "ivory"),
    ]
    canvas = Image.new("RGB", (954, 1560), "#f4f4ee")
    draw = ImageDraw.Draw(canvas)

    def title(x, y, s, size=22):
        draw.text(
            (x, y), s, font=ImageFont.truetype("DejaVuSans.ttf", size), fill="#1b3531"
        )

    title(32, 23, "How much structure survives a color change?", 34)
    title(
        32,
        79,
        "Same foreground, detail IDs and gains in each row. Only the RGB grid changes.",
        19,
    )
    for j, s in enumerate(("Training region", "Original tint", "Local shading")):
        title(32 + j * 302, 130, s)
    for i, (label, color) in enumerate(pairs):
        idx = model.classes[label][0]["annotation"]
        code = model.bank[f"c{idx}"]
        h, w = code.shape[:2]
        mask = np.unpackbits(model.bank[f"m{idx}"]).reshape(h * 4, w * 4)
        alpha = mask.reshape(h, 4, w, 4).mean((1, 3))
        for j, src in enumerate(
            (
                code,
                palette.recolor(code, alpha, color),
                material.recolor(code, alpha, color),
            )
        ):
            pix = np.rint(render(src[None], model.book)[0]).astype(np.uint8)
            im = Image.fromarray(np.dstack([pix, mask * 255]))
            ratio = 210 / max(im.size)
            im = im.resize(
                (round(im.width * ratio), round(im.height * ratio)),
                Image.Resampling.BICUBIC,
            )
            x, y = 32 + j * 302, 174 + i * 274
            draw.rectangle((x, y, x + 280, y + 226), fill="#dbdcd9")
            canvas.paste(im, (x + 140 - im.width // 2, y + 113 - im.height // 2), im)
        title(32, y + 231, f"{label}   /   {color}     ·     COCO annotation {idx}", 18)
    canvas.save("cache/material.png")


if __name__ == "__main__":
    comparison()
    main()
