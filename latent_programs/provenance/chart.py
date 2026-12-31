"""All original terms in alphabetical order, with all poses equally weighted."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .trace import ROOT

COLORS = ["#09685d", "#d17e34", "#b7c6ce", "#4a4760"]
INK = "#192e33"


def chart(records):
    page = Image.new("RGB", (1900, 1378), "#f7f6f1")
    draw = ImageDraw.Draw(page)

    def text(x, y, s, n=20, ink=INK):
        draw.text((x, y), s, font=ImageFont.load_default(size=n), fill=ink)

    text(30, 19, "What was under each learned shape?", 39)
    text(
        30,
        75,
        "All 64 original words   /   All 379 poses per fit   /   Each bar traces the three source views through the learned regions.",
        22,
    )
    for x, color, name in zip(
        [30, 362, 765, 1225],
        COLORS,
        [
            "Named object",
            "Other annotated object",
            "Neither or outside the frame",
            "No eligible target annotation",
        ],
        strict=True,
    ):
        draw.rounded_rectangle((x, 124, x + 30, 144), radius=4, fill=color)
        text(x + 42, 122, name, 21)
    text(
        30,
        163,
        "Each row compares the earlier grouping (top) with the current grouping (bottom). Numbers give the percentage on the named object.",
        20,
    )
    for i, (word, data) in enumerate(sorted(records.items())):
        x = 30 + 463 * (i // 16)
        y = 218 + 68 * (i % 16)
        draw.line((x, y - 6, x + 442, y - 6), fill="#d7dbd8")
        text(x, y + 14, word, 19)
        for j, method in enumerate(["fixed", "regrouped"]):
            fractions = np.mean([r["values"][8:12] for r in data[method]], axis=0)
            edges = x + 129 + np.rint(241 * np.r_[0, np.cumsum(fractions)]).astype(int)
            yy = y + 3 + 25 * j
            for k, color in enumerate(COLORS):
                if edges[k + 1] > edges[k]:
                    draw.rectangle(
                        (edges[k], yy, edges[k + 1] - 1, yy + 18), fill=color
                    )
            text(
                x + 379,
                yy - 2,
                f"{100 * fractions[0]:.1f}%",
                18,
                COLORS[0] if j else INK,
            )
    text(
        30,
        1326,
        "Measured on the training photos using evaluation masks. Region weights are taken before smoothing. These percentages do not measure recognition.",
        20,
    )
    return page


if __name__ == "__main__":
    chart(json.loads((ROOT / "evaluation.json").read_text())).save(ROOT / "sources.png")
