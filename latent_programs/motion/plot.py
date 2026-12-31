"""Public comparison figure using evaluation coordinates only, no source images."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pilot import interval


def main():
    results = json.loads(Path("run/motion_transfer_fresh.json").read_text())["results"]
    canvas = Image.new("RGB", (1140, 670), "#f6f6f2")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, label, size=19, bold=False, color="#1d303c"):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        pen.text((x, y), label, font=font, fill=color)

    text(30, 24, "How far did the edit land from its target?", 33, True)
    text(
        30,
        84,
        "Eight new scenes    /    four held-out views per scene    /    lower is better",
        20,
    )
    methods = {
        "stereo": ("Stereo + nearest points", "#087e74"),
        "tree": ("Stereo + tree", "#ba4b2d"),
        "flat": ("Flat + nearest points", "#58648b"),
    }
    for j, (label, color) in enumerate(methods.values()):
        left = 32 + j * 359
        pen.ellipse((left, 141, left + 16, 157), fill=color)
        text(left + 25, 136, label, 18, True, color)
    for tick in range(0, 31, 5):
        x = 240 + tick * 27
        pen.line((x, 200, x, 622), fill="#ccd5d6")
        text(x - 7, 625, str(tick), 16)
    text(1080, 625, "px", 16)
    names = (
        "Book",
        "Perfume",
        "Fruit juice",
        "Fire extinguisher",
        "Vase",
        "Cap",
        "Motor",
        "Pinecone",
    )
    for i, (r, name) in enumerate(zip(results, names, strict=True)):
        y = 221 + 53 * i
        text(32, y - 12, name)
        for j, (key, (_, color)) in enumerate(methods.items()):
            x = 240 + 27 * r["stats"][key]["error"]
            v = y + (j - 1) * 13
            pen.line((240, v, x, v), fill=color, width=2)
            pen.ellipse((x - 5, v - 5, x + 5, v + 5), fill=color)
    canvas.save("motion/transfer.png")
    for k in ("ssim", "center_mae", "mae"):
        delta = [
            float(
                np.mean(
                    [
                        a[k] - b[k]
                        for a, b in zip(
                            r["metrics"]["stereo"], r["metrics"]["flat"], strict=True
                        )
                    ]
                )
            )
            for r in results
        ]
        print(k, delta, interval(delta))


if __name__ == "__main__":
    main()
