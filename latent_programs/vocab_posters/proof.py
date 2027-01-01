"""Render raw subtrees in a normalized test frame with the regular Python compiler."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tabby.program import apply, poly, signal, transform


def frame(p):
    q = deepcopy(p)
    points = np.concatenate(
        [
            apply(transform(s["parent"], q["groups"]), poly(s))
            for s in q["surfaces"].values()
        ]
    )
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    scale = 205 / max(np.ptp(points, axis=0))
    q["groups"]["world"].update(
        pivot=center.tolist(), shift=(128 - center).tolist(), scale=scale
    )
    q["groups"]["paper"] = {"pivot": [128, 128]}
    q["surfaces"]["paper"] = {
        "parent": "paper",
        "outline": [-1, -1, 257, -1, 257, 257, -1, 257],
        "depth": 0,
        "tone": {"base": [214, 226, 227]},
        "tilt": False,
    }
    return q


def sheet(out):
    data = json.loads(subprocess.check_output(["node", "vocab_posters/build.mjs"]))
    tile = 158
    title = 74
    margin = 20
    cols = 8
    rows = (len(data) + cols - 1) // cols
    bg = "#f9f7ed"
    im = Image.new(
        "RGB", (cols * tile + 2 * margin, rows * (tile + 25) + title + margin), bg
    )
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("tabby/fonts/OpenSans-Regular.ttf", 15)
    heading = ImageFont.truetype("tabby/fonts/OpenSans-Bold.ttf", 23)
    draw.text(
        (margin, 9),
        f"{len(data)} reusable subjects from seven poster settings",
        fill="#113940",
        font=heading,
    )
    draw.text(
        (margin, 41),
        "Extracted subject groups with their original materials, centered independently and rendered by Tabby.",
        fill="#3c5662",
        font=font,
    )
    for i, (name, item) in enumerate(data.items()):
        x = margin + i % cols * tile
        y = title + i // cols * (tile + 25)
        rgb = signal(frame(item["scene"]), size=tile - 5)
        im.paste(Image.fromarray(rgb.round().astype("uint8")), (x, y))
        draw.text(
            (x + 2, y + tile - 4), name.replace("_", " "), fill="#15373b", font=font
        )
    out = Path(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    im.save(out)


if __name__ == "__main__":
    sheet(sys.argv[1] if len(sys.argv) > 1 else "run/vocab_posters/subjects.png")
