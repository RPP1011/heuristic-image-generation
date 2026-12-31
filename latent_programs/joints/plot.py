"""Plot displacement errors without distributing source frames."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .data import FRESH


def main():
    stats = json.loads(Path("run/joint_results.json").read_text())["objects"]
    page = Image.new("RGB", (1140, 680), "#f5f4ed")
    pen = ImageDraw.Draw(page)

    def text(x, y, s, sz=19, bold=False, fill="#142e31"):
        pen.text(
            (x, y),
            s,
            font=ImageFont.truetype(
                "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", sz
            ),
            fill=fill,
        )

    text(36, 25, "How far did the moving points miss?", 35, True)
    text(
        36,
        83,
        "Mean 3D error in scene units    /    12 depth views per state    /    lower is better",
    )
    legend = [
        ("joint", "Fitted motion", "#037467"),
        ("slide", "Translation only", "#bd5629"),
        ("still", "No motion", "#576689"),
    ]
    for i, (_, s, c) in enumerate(legend):
        text(36 + 300 * i, 133, s, 19, True, c)
    for i in range(8):
        x = 210 + 120 * i
        pen.line((x, 191, x, 630), fill="#d3dbd6")
        text(x - 12, 636, f"{i * 0.1:.1f}", 17)
    labels = [
        "USB drive",
        "Utility knife",
        "Folding chair",
        "Refrigerator",
        "Oven",
        "Scissors",
        "Stapler",
        "Washer",
    ]
    for i, (name, label) in enumerate(zip(FRESH, labels, strict=True)):
        y = 218 + 55 * i
        text(36, y - 12, label)
        for j, (key, _, color) in enumerate(legend):
            x = 210 + 1200 * stats[name]["12"][key]
            v = y + 13 * (j - 1)
            pen.line((210, v, x, v), fill=color, width=3)
            pen.ellipse((x - 5, v - 5, x + 5, v + 5), fill=color)
    page.save("joints/errors.png")


if __name__ == "__main__":
    main()
