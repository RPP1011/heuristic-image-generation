"""Show performance across all categories for full and occluded sources."""

import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import ROOT

INK = "#173e3a"
LIGHT = "#536d66"
TEAL = "#087c6c"
RUST = "#b55429"
GRID = "#d6dfd9"
PAPER = "#f8f8f3"


@lru_cache(maxsize=12)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def chart():
    a = json.loads((ROOT / "landmarks.json").read_bytes())["all"]
    b = json.loads((ROOT / "completion.json").read_bytes())
    reports = [a["complete"], a["hidden"], b["hidden"]]
    categories = sorted(a["complete"]["categories"])
    assert all(set(r["categories"]) <= set(categories) for r in reports)
    image = Image.new("RGB", (1560, 1354), PAPER)
    pen = ImageDraw.Draw(image)

    def label(x, y, s, size=18, bold=False, color=INK, anchor="la"):
        pen.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    label(44, 32, "Where does the same part appear?", 43, True)
    label(
        46,
        103,
        "Each dot shows the percentage of landmarks placed within 10% of the longer side of the target box.",
        23,
    )
    label(
        46,
        142,
        "Each pair has equal weight within its category. The last column uses a fresh set of pairs.",
        21,
        False,
        LIGHT,
    )
    endpoints = [244 + 437 * i for i in range(3)]
    maximum = max(
        max(row["mean"][k][1] for k in (2, -1))
        for r in reports
        for row in r["categories"].values()
    )
    limit = int(np.ceil(maximum * 10)) * 10

    def at(x, v):
        return x + 270 * (100 * v) / limit

    for col, (x, r) in enumerate(zip(endpoints, reports, strict=True)):
        label(
            x,
            215,
            ["Full photo", "Vertical stripe", "Horizontal stripe"][col],
            26,
            True,
        )
        label(
            x,
            257,
            f"{r['pairs']:,} pairs  ·  {r['landmarks']:,} points",
            18,
            False,
            LIGHT,
        )
        for tick in [0, limit // 2, limit]:
            z = at(x, tick / 100)
            label(z, 306, str(tick) + "%", 15, False, LIGHT, "ma")
            pen.line((z, 333, z, 1128), fill=GRID, width=1)
        label(x + 391, 306, "Change", 15, True, LIGHT, "ra")
    for j, w in enumerate(categories + ["Mean"]):
        y = 355 + j * 43 + (16 if j == len(categories) else 0)
        if w == "Mean":
            pen.rectangle((34, y - 23, 1526, y + 23), fill="#e1eee8")
        label(
            46,
            y,
            w.replace("pottedplant", "potted plant")
            .replace("tvmonitor", "TV monitor")
            .capitalize(),
            20,
            w == "Mean",
            anchor="lm",
        )
        for x, r in zip(endpoints, reports, strict=True):
            if w == "Mean":
                old, new = [r["mean"][k][1][0] for k in [2, -1]]
            elif w in r["categories"]:
                old, new = [r["categories"][w]["mean"][k][1] for k in [2, -1]]
            else:
                label(x + 133, y, "No observations", 17, False, LIGHT, "mm")
                continue
            p, q = at(x, old), at(x, new)
            shade = TEAL if new > old else RUST
            pen.line((p, y, q, y), fill=shade, width=3)
            pen.ellipse(
                (p - 7, y - 7, p + 7, y + 7), fill=PAPER, outline=LIGHT, width=3
            )
            pen.ellipse((q - 5, y - 5, q + 5, y + 5), fill=shade)
            label(
                x + 390, y, f"{100 * (new - old):+.2f} pp", 18, w == "Mean", shade, "rm"
            )
    label(45, 1202, "Open circles", 18, True)
    label(200, 1202, "Earlier smooth matcher", 18)
    label(485, 1202, "Filled dots", 18, True)
    label(
        620,
        1202,
        "Relative positions in columns 1 and 2, reliable interpolation in column 3.",
        18,
    )
    label(
        46,
        1249,
        "Green indicates a gain and orange a loss. Changes are percentage points. Stripe columns count only hidden points.",
        18,
        False,
        LIGHT,
    )
    label(
        46,
        1285,
        "SPair-71k  /  The first two columns use the validation pairs. The third uses 2,048 reserved pairs before filtering for covered points.",
        17,
        False,
        LIGHT,
    )
    image.save(ROOT / "categories.png")


if __name__ == "__main__":
    chart()
