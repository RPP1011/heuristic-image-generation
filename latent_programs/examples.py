"""Render the reported group test from the released codes. No source photos required."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from codec import render
from program import ROOT


def main():
    run = ROOT / "run"
    book = np.load(run / "book.npy")
    top = json.loads((run / "rulebook.json").read_text())["1"][0]
    stamp = json.loads((run / "groups.json").read_text())["transfers"]
    canvas = Image.new("RGB", (1024, 374), "#f3f2ec")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=18, color="#174839"):
        draw.text((x, y), text, font=ImageFont.load_default(size=size), fill=color)

    def display(x, code, outline=False):
        pixels = render(np.asarray(code, dtype=np.uint8).reshape(1, 2, 2, 5), book)[0]
        tile = Image.fromarray(pixels.round().astype("uint8"))
        canvas.paste(tile.resize((216, 216), Image.Resampling.NEAREST), (x, 84))
        if outline:
            draw.rectangle((x + 108, 84, x + 215, 191), outline="#ff6b31", width=4)

    label(24, 17, "Predict the upper-right family", 23)
    label(532, 17, "Transfer the same four patterns", 23)
    label(24, 48, "Held-out cells with three matching neighbors")
    label(532, 48, "Keep the colors of each destination")
    for i, (kind, title) in enumerate(
        [("hit", "Correct prediction"), ("miss", "Failed prediction")]
    ):
        x = 24 + 240 * i
        display(x, top[kind]["code"], True)
        label(x, 311, title)
        label(x, 338, "Observed #" + str(top[kind]["code"][1][3]), 16, "#525a54")
    for i, example in enumerate(reversed(stamp["scales"][0]["examples"])):
        x = 532 + 240 * i
        display(
            x,
            [
                c + [p, 8]
                for c, p in zip(example["colors"], stamp["patterns"], strict=True)
            ],
        )
        label(x, 311, "COCO " + str(example["source"]))
        label(
            x, 338, "Shape cosine {:.3f}".format(example["mean_cosine"]), 16, "#525a54"
        )
    canvas.save(ROOT / "interventions.png")


if __name__ == "__main__":
    main()
