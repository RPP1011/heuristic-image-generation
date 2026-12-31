"""Plot aggregate results or render local best and worst held-out examples."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import locked
from . import view3d as v
from .anchor_replay import GRAY, GREEN, ORANGE, PAPER, heat, paste, text
from .interval_combined import load
from .interval_eval import OUT, ROOT, TINT, measure, select
from .program import Scene


def chart(report, check):
    im = Image.new("RGB", (1120, 530), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 32, 25, "What changes when the camera moves in smaller steps?", 30, True)
    text(
        d,
        32,
        78,
        "Gain over eight-view stereo   /   Same 16,384 points   /   Paired 95% intervals by subject",
        20,
        color=GRAY,
    )
    for j, (label, group, comparison, field, scale, limit) in enumerate(
        [
            ("RGB error reduction", "images", "confidence-base", "mae", -1, 1),
            ("SSIM increase", "images", "confidence-base", "ssim", 1, 0.025),
            ("Within 3% of radius  (pp)", "geometry", "dense-base", "within", 100, 30),
            ("Local tint share  (pp)", "edits", "combined-base", "fraction", 100, 12),
        ]
    ):
        x = 32 + 555 * (j % 2)
        y = 140 + 158 * (j // 2)
        text(d, x, y, label, 20, True)
        data = check if field == "fraction" else report
        for k, (name, color) in enumerate([("shield", GREEN), ("orbit", ORANGE)]):
            a = (
                data["summary"][name][group]["differences"][comparison][field]
                if field != "fraction"
                else data["summary"][name]["differences"][comparison][field]
            )
            m = a["mean"] * scale
            low, high = sorted(np.array(a["ci"]) * scale)
            p, q, c = x + 125 + np.array([low, high, m]) * 263 / limit
            h = y + 52 + 43 * k
            text(
                d,
                x,
                h,
                "24 subjects" if not k else "12 subjects",
                16,
                color=color,
                align="lm",
            )
            d.line((x + 125, h, x + 388, h), fill="#d8dfdc", width=2)
            d.line((p, h, q, h), fill=color, width=4)
            d.ellipse((c - 7, h - 7, c + 7, h + 7), fill=color)
            text(
                d,
                x + 410,
                h,
                f"{m:.4f}" if scale == 1 else f"{m:.2f}",
                18,
                True,
                color,
                "lm",
            )
    text(
        d,
        32,
        455,
        "Each axis starts at zero. Higher values favor the revised scene. pp = percentage points.",
        17,
        color=GRAY,
    )
    text(
        d,
        32,
        488,
        "Tint uses the follow-up test with refreshed confidence and a fixed selection of 64 points.",
        17,
        color=GRAY,
    )
    im.save(Path(__file__).with_name("interval.png"))


def extremes(records):
    items = []
    for rec in records:
        for view in rec["views"]:
            m = view["metrics"]
            visible = [r for r in rec["visible"] if r["view"] == view["view"]]
            if visible:
                items.append(
                    (m["confidence"]["mae"] - m["base"]["mae"], rec, view, visible[0])
                )
    items.sort(key=lambda a: a[0])
    return items[0], items[-1]


def gallery(report, check):
    im = Image.new("RGB", (1240, 1110), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 25, 20, "The largest gains and losses on held-out views", 31, True)
    text(
        d,
        25,
        68,
        "One visible click per view. The ring marks the target. Orange shows how much the RGB values changed.",
        18,
        color=GRAY,
    )
    for k, title in enumerate(
        [
            "Held-out photo",
            "Stereo",
            "Updated",
            "Image change",
            "Old tint effect",
            "New tint effect",
        ]
    ):
        text(d, 25 + 200 * k, 117, title, 18, True)
    saved = {a["key"]: a for a in check["scenes"]}
    rows = report["scenes"]
    for i, (delta, rec, view, row) in enumerate(
        (*extremes(rows[:24]), *extremes(rows[24:]))
    ):
        a, b, o, r, src, cams, rgb = load(rec)
        j = view["view"]
        cmd = rec["commands"][row["query"]]
        old = Scene(a).select(cmd["path"])
        new = select(b, o, r, src, cmd["path"], cmd["direction"])[0]
        first, (x,) = locked.draw(a, o, r, src, cams[j], [old], TINT)
        last, (y,) = locked.draw(b, o, r, src, cams[j], [new], TINT)
        target = np.array(row["target"])
        previous = measure(first, x, target)["fraction"]
        current = measure(last, y, target)["fraction"]
        recorded = next(
            p
            for p in saved[rec["key"]]["visible"]
            if p["view"] == j and p["query"] == row["query"]
        )
        np.testing.assert_allclose(
            [
                previous,
                current,
                v.metrics(rgb[j], last)["mae"] - v.metrics(rgb[j], first)["mae"],
            ],
            [row["base"]["fraction"], recorded["fraction"], delta],
            atol=1e-6,
        )
        top = 152 + i * 231
        for k, tile in enumerate(
            [rgb[j], first, last, heat(first, last), heat(first, x), heat(last, y)]
        ):
            paste(
                im,
                (25 + 200 * k, top),
                tile,
                marker=target if k >= 4 else None,
                size=190,
            )
        text(
            d,
            25,
            top + 198,
            f"{rec['key']}   /   {rec['category']}   /   view {j:02d}   /   click {row['query']}",
            17,
            color=GRAY,
        )
        text(
            d,
            555,
            top + 198,
            f"RGB error  {delta:+.2f}",
            17,
            True,
            GREEN if delta < 0 else ORANGE,
        )
        text(
            d,
            825,
            top + 198,
            f"Local share   {previous:.1%}  →  {current:.1%}",
            17,
            True,
            GREEN if current > previous else ORANGE,
        )
    im.save(ROOT / "gallery.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", action="store_true")
    parser.add_argument("--gallery", action="store_true")
    args = parser.parse_args()
    report = json.loads(OUT.read_text())
    check = json.loads(OUT.with_name("motion_interval_combined.json").read_text())
    if args.chart:
        chart(report, check)
    if args.gallery:
        gallery(report, check)
