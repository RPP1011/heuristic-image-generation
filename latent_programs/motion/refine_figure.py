"""All per-scene differences and three replay examples from the independent check."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .anchor_replay import GRAY, GREEN, INK, ORANGE, PAPER, heat, paste, text
from .refine_confirm import CACHE, DEST


def change(rec, metric, baseline="base"):
    sign = -1 if metric == "mae" else 1
    return sign * float(
        np.mean(
            [row["tracks"][metric] - row[baseline][metric] for row in rec["frames"]]
        )
    )


def chart(cases):
    n = len(cases)
    end = 169 + 34 * n
    im = Image.new("RGB", (1110, end + 100), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 30, 21, "Can tracking improve the 3D positions?", 31, True)
    text(
        d,
        30,
        71,
        f"{n} new MOVi-E scenes     /     four withheld views each     /     eight calibrated source images",
        18,
        color=GRAY,
    )
    for x, s in (
        (30, "Scene"),
        (145, "Moved"),
        (289, "RGB error reduction"),
        (727, "SSIM gain"),
    ):
        text(d, x, 119, s, 18, True)
    for i, a in enumerate(cases):
        y = 172 + i * 34
        text(d, 31, y, a["id"], 16, True)
        text(
            d,
            145,
            y,
            f"{sum(b['changed'][0] for b in a['trace']) / a['codes']:.1%}",
            16,
            color=GRAY,
        )
    for key, x in (("mae", 420), ("ssim", 825)):
        vals = [change(a, key) for a in cases]
        top = max(max(map(abs, vals)), 1e-9)
        d.line((x, 160, x, end - 5), fill=INK)
        for i, z in enumerate(vals):
            y = 179 + i * 34
            color = GREEN if z > 0 else ORANGE if z < 0 else GRAY
            d.line((x - 135, y, x + 135, y), fill="#dce2de")
            d.line((x, y, x + 135 * z / top, y), fill=color, width=8)
            text(d, x + 149, y - 7, f"{z:+.4f}" if z else "0.0000", 16, True, color)
        text(d, x - 52, end + 9, f"Mean  {np.mean(vals):+.4f}", 17, True)
    text(
        d,
        30,
        end + 53,
        "Moved is the share of codes that changed position. Right is better. Each metric has its own scale.",
        17,
        color=GRAY,
    )
    im.save(Path(__file__).with_name("refine.png"))


def gallery(cases):
    order = sorted(cases, key=lambda a: change(a, "mae"))
    im = Image.new("RGB", (1182, 969), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 22, 20, "Tracking the same color samples across views", 32, True)
    text(
        d,
        22,
        76,
        "Best, median and worst scenes by average error reduction. Each row shows the view with the largest change.",
        17,
        color=GRAY,
    )
    for k, head in enumerate(
        ("Reference", "Previous", "Tracked", "Difference", "Shuffled depth")
    ):
        text(d, 22 + k * 230, 123, head, 18, True)
    for i, a in enumerate((order[-1], order[len(order) // 2], order[0])):
        with np.load(CACHE / (a["key"] + "_images.npz")) as f:
            images = f["images"]
        j = int(
            np.argmax(
                np.abs(images[:, 1].astype(float) - images[:, 2]).mean(axis=(1, 2, 3))
            )
        )
        ref, base, new, control = images[j]
        vals = a["frames"][j]
        y = 156 + 255 * i
        for k, array in enumerate((ref, base, new, heat(base, new), control)):
            paste(im, (22 + k * 230, y), array, size=217)
        text(
            d,
            22,
            y + 224,
            f"Scene {a['id']}   /   frame {(5, 11, 17, 23)[j]}",
            15,
            True,
        )
        for k, method in ((1, "base"), (2, "tracks"), (4, "shuffle")):
            text(d, 22 + 230 * k, y + 224, f"MAE   {vals[method]['mae']:.3f}", 16, True)
    text(
        d,
        22,
        932,
        "Orange shows absolute change from the previous renderer. The differences are small at 128 × 128.",
        17,
        color=GRAY,
    )
    im.save(CACHE / "tracks.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gallery", action="store_true")
    records = json.loads(DEST.read_text())["scenes"]
    chart(records)
    if p.parse_args().gallery:
        gallery(records)
