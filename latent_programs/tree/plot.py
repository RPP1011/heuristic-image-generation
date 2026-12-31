"""Publish the error chart, keep the six example renders in the local cache."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .fit import ROOT
from .viewer import NAMES

INK = "#183747"
DARK = "#102a39"
MUTED = "#486373"
TEAL = "#036b5c"
ACCENT = "#c45120"
PAPER = "#f6f8f9"


def font(n, bold=False):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", n)


def draw_report(rows, renders):
    w = 1280
    h = 1500 if renders else 900
    img = Image.new("RGB", (w, h), PAPER)
    d = ImageDraw.Draw(img)

    def text(x, y, label, size=20, fill=INK, bold=False):
        d.text((x, y), label, font=font(size, bold), fill=fill, anchor="lm")

    d.rectangle([0, 0, w, 139], fill=DARK)
    text(44, 36, "MOTION STUDY     /     06 HELD-OUT ROBOTS", 17, "#8ae5d4", True)
    text(
        44,
        89,
        "Combining movements in a new view"
        if renders
        else "Which joint carries the other?",
        41,
        "white",
        True,
    )
    if renders:
        text(
            44,
            175,
            "All controls at full travel, shown from the first withheld camera. Pink marks the smallest inferred group.",
            21,
        )
        for j, label in enumerate(
            ["Add offsets", "Nested", "Extra view", "Edit", "Reference"]
        ):
            text(202 + j * 210, 225, label, 21, INK, True)
    else:
        text(
            44,
            176,
            "Mean error on moving points in millimeters. Lower is better. Each row averages three unseen combinations.",
            20,
        )
        for j, (label, color) in enumerate(
            [("Add offsets", MUTED), ("Nested", ACCENT), ("Extra view", TEAL)]
        ):
            x = 249 + j * 293
            d.rectangle([x, 215, x + 27, 229], fill=color)
            text(x + 40, 222, label, 19, color, True)
    for i, row in enumerate(rows):
        name = row["name"]
        y = 255 + i * (195 if renders else 91)
        changed = row["probe"]["initial"] != row["probe"]["selected"]
        text(44, y + (78 if renders else 39), NAMES[name], 18, INK, True)
        if renders:
            prefix = name + ("_probe" if changed else "")
            k = row["active"].index(min(row["active"]))
            files = [
                name + "_add",
                name + "_tree",
                prefix + "_tree",
                prefix + f"_edit{k}",
                name + "_target",
            ]
            for j, path in enumerate(files):
                with Image.open(ROOT / (path + ".png")) as patch:
                    img.paste(
                        patch.resize((184, 184), Image.Resampling.NEAREST),
                        (202 + j * 210, y),
                    )
            text(
                44,
                y + 110,
                "Order changed" if changed else "Order retained",
                16,
                TEAL if changed else MUTED,
            )
        else:
            for j, (key, color) in enumerate(
                [("add", MUTED), ("initial", ACCENT), ("tree", TEAL)]
            ):
                x = 249
                value = 1000 * row["methods"][key]["moving"]
                stop = x + 8 * value
                top = y + 23 * j
                d.rectangle([x, top, stop, top + 14], fill=color)
                text(stop + 10, top + 6, f"{value:.1f}", 17, color, True)
            d.line([44, y + 78, 1236, y + 78], fill="#dbe2e5")
    text(
        44,
        h - 43,
        "The extra view is a follow-up on the same robots. It shows two controls together from one calibration camera.",
        19,
        MUTED,
    )
    img.save(
        ROOT / "examples.png" if renders else Path(__file__).with_name("errors.png")
    )


if __name__ == "__main__":
    robots = json.loads(Path("run/tree_recheck.json").read_text())["robots"]
    draw_report(robots, False)
    draw_report(robots, True)
