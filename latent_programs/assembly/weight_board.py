"""Weight usage chart and diagnostic replay. No dataset access."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .budget import DEST, Budget
from .fetch import ROOT
from .program import WEIGHTS, Vocabulary, points, unpack
from .render import view

INK = "#132f3f"
MUTED = "#455f6d"
TEAL = "#00766d"
OCHRE = "#ad491f"
MID = "#9bb7c3"
PAPER = "#f8faf9"


def text(d, x, y, s, n=17, bold=False, color=INK, anchor="lt"):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    d.text((x, y), s, fill=color, font=ImageFont.truetype(face, n), anchor=anchor)


def chart():
    rows = json.loads(Path("run/assembly_weight_use.json").read_text())["learned"][
        "slots"
    ]
    rows.sort(key=lambda v: -v["sampling_share"])
    im = Image.new("RGB", (1160, 680), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 40, 32, "Where the 20 bytes go", 36, True)
    text(
        d,
        40,
        96,
        "Each slot gets 5 bits. The bars show how often the decoder draws a point from that region.",
        21,
    )
    for tick in [0, 3, 6, 9, 12]:
        y = 444 - 20 * tick
        d.line((84, y, 1110, y), fill="#d5dfe1", width=2)
        text(d, 73, y, f"{tick}%", 15, False, MUTED, "rm")
    for j, row in enumerate(rows):
        x = 90 + j * 32
        c = TEAL if j < 8 else (OCHRE if j >= 24 else MID)
        height = round(2000 * row["sampling_share"])
        d.rectangle((x, 444 - max(1, height), x + 23, 444), fill=c)
        text(d, x + 12, 462, str(row["slot"]), 14, False, INK, "mt")
    text(d, 90, 497, "Region ID, sorted by share of sampled points", 16, False, MUTED)
    for left, ids, c in [
        (42, rows[:8], TEAL),
        (403, rows[8:24], MUTED),
        (770, rows[24:], OCHRE),
    ]:
        text(
            d,
            left,
            548,
            f"{len(ids) * 5} bits    {sum(v['sampling_share'] for v in ids):.2%} of points",
            21,
            True,
            c,
        )
    text(
        d,
        42,
        614,
        "Mean probability over 2,048 training codes after raising the density to the fourth power.",
        17,
        False,
        MUTED,
    )
    text(
        d,
        42,
        642,
        "A low average can hide rare but important details. The smallest bars are drawn at least one pixel tall.",
        17,
        False,
        MUTED,
    )
    im.save(ROOT / "usage.png")


def ablate(model):
    rows = json.loads(DEST.read_text())["cases"]

    def loss(r):
        return r["scores"]["full"]["iou"] - r["scores"]["quiet"]["iou"]

    rows.sort(key=loss, reverse=True)
    plan = Budget(model)
    im = Image.new("RGB", (1120, 976), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 30, 23, "What disappears when eight slots are reset?", 31, True)
    text(
        d,
        30,
        79,
        "Ranked by the drop in silhouette overlap after resetting the least sampled regions.",
        19,
    )
    text(
        d,
        30,
        110,
        "Each row uses the same subject and camera. Scores average three cameras.",
        18,
        False,
        MUTED,
    )
    for i, title in enumerate(["Full code", "Reset quiet", "Reset busy", "Reallocate"]):
        text(d, 279 + 227 * i, 167, title, 20, True, INK, "mt")
    for j, rank in enumerate([0, 6, 63, 127]):
        case = rows[rank]
        y = 207 + 187 * j
        text(d, 30, y + 45, f"ID {case['id']}", 18, True)
        text(d, 30, y + 77, f"Rank {rank + 1}", 16, False, MUTED)
        for i, name in enumerate(["full", "quiet", "busy", "swap"]):
            q = unpack(bytes.fromhex(case["codes"][name]))
            f = plan.restore(q) if name == "swap" else model.decode(q)
            xyz = points(f)[0]
            tile = (
                Image.fromarray(view(xyz, 0)[0])
                .crop((18, 22, 110, 106))
                .resize((161, 147))
            )
            x = 279 + 227 * i
            im.paste(tile, (x - 80, y))
            text(
                d, x, y + 153, f"{case['scores'][name]['iou']:.3f}", 17, True, INK, "mt"
            )
    im.save(ROOT / "ablation.png")


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    chart()
    if DEST.exists():
        with np.load(WEIGHTS) as w:
            ablate(Vocabulary(w, "learned"))
