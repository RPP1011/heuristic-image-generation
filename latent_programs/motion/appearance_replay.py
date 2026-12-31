"""Plot all visibility histories and replay an eight-byte program on fixed IDs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import appearance, locked
from . import view3d as v
from .anchor_replay import GRAY, GREEN, INK, ORANGE, PAPER, heat, paste, text
from .appearance_eval import DEST, OUT, TIMES
from .occlusion_movi import FRAMES
from .return_eval import TINT, measure
from .shield_eval import CACHE
from .shield_replay import load


def chart(rows):
    im = Image.new("RGB", (1150, 1180), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 25, 23, "What did the eight source frames see?", 31, True)
    text(
        d,
        25,
        76,
        "One row per hidden-to-visible event. Dark gold marks the hidden query. The four query times are outlined.",
        18,
        color=GRAY,
    )
    for x, col, label in [
        (25, GREEN, "Visible"),
        (156, ORANGE, "Hidden"),
        (285, "#9aafb6", "Outside"),
        (420, "#e4a316", "Hidden query"),
    ]:
        d.rectangle((x, 114, x + 16, 130), fill=col)
        text(d, x + 24, 114, label, 16)
    text(d, 25, 162, "Scene / click", 15, True)
    for t in range(24):
        x = 172 + 26 * t
        text(d, x, 169, str(t), 14, t in TIMES, INK if t in TIMES else GRAY, "mm")
    text(d, 816, 162, "Mismatch", 15, True)
    text(d, 991, 162, "Outcome", 15, True)
    for i, (key, row) in enumerate(
        sorted(rows, key=lambda pair: pair[1]["hidden_neighbors"])
    ):
        y = 194 + 22 * i
        text(
            d,
            25,
            y + 9,
            f"{key}    /    {row['query']:02d}",
            14,
            color=GRAY,
            align="lm",
        )
        for t, s in enumerate(row["states"]):
            x = 172 + 26 * t
            color = (
                "#e4a316"
                if t == row["hidden"]
                else {0: ORANGE, 1: GREEN, -1: "#9aafb6"}[s]
            )
            if t in TIMES:
                d.rectangle((x - 11, y, x + 11, y + 17), fill=color)
            else:
                d.rectangle((x - 6, y + 4, x + 6, y + 13), fill=color)
            if t in [FRAMES[j] for j in v.TARGET]:
                d.rectangle((x - 11, y, x + 11, y + 17), outline=INK)
        a, b = row["error"]
        text(d, 816, y + 9, f"{a:.1f}  →  {b:.1f}", 14, align="lm")
        status = row["outcome"]
        text(
            d,
            991,
            y + 9,
            status.capitalize(),
            14,
            True,
            GREEN if status == "pass" else ORANGE,
            "lm",
        )
    text(
        d,
        25,
        1116,
        "Wide bars are observed frames. Small bars show evaluation labels only. Mismatch is measured at the hidden and return times.",
        16,
        color=GRAY,
    )
    text(
        d,
        25,
        1150,
        "The edit appears at 35 or below. A leak shows it too early. Suppressed means the edit stayed off when the point returned.",
        16,
        color=GRAY,
    )
    im.save(Path(__file__).with_name("appearance.png"))


def replay(rec, trial, k):
    scene, o, r, cams = load(rec)
    src = [cams[j] for j in v.SOURCE]
    command = rec["commands"][k]
    ids = scene.select(command["path"])
    code = trial["codes"][k]["search"]
    with np.load(CACHE / (rec["key"] + ".npz")) as f:
        rgb = f["rgb"]
    confirm = appearance.observe(
        rgb[list(v.SOURCE)], src, o, r, command["path"], command["click"]
    )
    assert confirm["search"] == code
    im = Image.new("RGB", (1090, 825), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 22, 21, f"MOVi-E   /   {rec['key']}   /   click {k}", 29, True)
    text(
        d,
        22,
        73,
        "Mismatch bytes at the eight observed frames     "
        + str(list(bytes.fromhex(code))),
        18,
        color=GRAY,
    )
    for col, j in enumerate(v.TARGET):
        x = 22 + 266 * col
        row = next((a for a in rec["rows"] if a["query"] == k and a["view"] == j), None)
        base, (edit,) = locked.draw(scene.base, o, r, src, cams[j], [ids], TINT)
        show, trace = appearance.visible(code, TIMES, FRAMES[j])
        target = None if row is None else row["target"]
        truth = "Outside" if row is None else "Visible" if row["visible"] else "Hidden"
        if row:
            assert (
                measure(base, edit, np.asarray(target))["local"] == row["base"]["local"]
            )
        if not show:
            edit = base
        text(d, x, 120, f"Frame {FRAMES[j]}   /   {truth}", 18, True)
        text(
            d,
            x,
            150,
            f"{trace['mismatch']:.1f}    {'Show' if show else 'Hide'}",
            17,
            color=GREEN if show else ORANGE,
        )
        for l, a in enumerate([rgb[j], edit, heat(base, edit)]):
            paste(
                im, (x, 184 + l * 193), a, marker=target if l != 1 else None, size=187
            )
    text(
        d,
        22,
        777,
        "Reference  /  render  /  tint effect. The ring marks the reference position. All four views use the same IDs.",
        17,
        color=GRAY,
    )
    dest = CACHE / (rec["key"] + f"_{k}_appearance.png")
    im.save(dest)
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", action="store_true")
    p.add_argument("--scene")
    p.add_argument("--query", type=int, default=0)
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.chart:
        results = json.loads(
            DEST.with_name("motion_appearance_checks.json").read_text()
        )["scenes"]
        chart([(rec["key"], e) for rec in results for e in rec["episodes"]])
    if args.scene:
        inputs = [
            next(
                rec
                for rec in json.loads(file.read_text())["scenes"]
                if rec["key"] == args.scene
            )
            for file in (OUT, DEST)
        ]
        replay(*inputs, args.query)
