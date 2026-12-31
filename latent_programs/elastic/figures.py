"""All pair checks in their frozen order and the first five complete triples."""

import io
import json
from contextlib import ExitStack
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from discovery.review import SET, tasks

from .data import ROOT


def main():
    report = json.loads((ROOT / "contain.json").read_bytes())["records"]
    lookup = {(tuple(t), s): k for k, (kind, t, s) in tasks().items() if kind == "pair"}
    keys = [lookup[(a, r, b), s] for a, r, b, s in SET["pairs"]]
    assert set(keys) == report.keys()
    stages = ["images", "framed", "contained"]
    ink = "#123a35"
    paper = "#f5f4ec"

    def text(d, x, y, label, size, bold=False):
        d.text(
            (x, y),
            label,
            font=ImageFont.truetype(
                "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
            ),
            fill=ink,
        )

    with ExitStack() as stack:
        archives = [stack.enter_context(ZipFile(ROOT / (k + ".zip"))) for k in stages]

        def image(i, key):
            return Image.open(io.BytesIO(archives[i].read(key + ".png"))).convert("RGB")

        main = Image.new("RGB", (850, 1628), paper)
        d = ImageDraw.Draw(main)
        text(d, 25, 16, "Fitting both subjects in the frame", 29, True)
        text(
            d,
            25,
            60,
            "First five pair prompts in frozen order. No cells or materials changed.",
            18,
        )
        for j, title in enumerate(["Uncorrected", "Move parents", "Move and fit"]):
            text(d, 25 + 272 * j, 100, title, 19, True)
        for i, key in enumerate(keys[:5]):
            y = 133 + i * 298
            a, r, b, s = SET["pairs"][i]
            pct = report[key][1]["percent"]
            text(d, 25, y, f"{a} {r} {b}   /   seed {s}   /   scale {pct}%", 17)
            for j in range(3):
                main.paste(image(j, key), (25 + j * 272, y + 28))
        main.save(ROOT / "framing.png")
        for i, name in enumerate(stages[1:], 1):
            sheet = Image.new("RGB", (2070, 2988), paper)
            d = ImageDraw.Draw(sheet)
            text(
                d,
                22,
                18,
                ["", "Translation alone", "Translation with a common scale"][i],
                34,
                True,
            )
            text(
                d,
                22,
                67,
                "100 pairs in both directions   /   complete scenes in frozen order   /   seed below each image",
                20,
            )
            for j, key in enumerate(keys):
                x = 22 + (j % 12) * 169
                y = 111 + (j // 12) * 169
                sheet.paste(
                    image(i, key).resize((143, 143), Image.Resampling.LANCZOS), (x, y)
                )
                a, r, b, s = SET["pairs"][j]
                r = {"left of": "←", "right of": "→", "above": "↑", "below": "↓"}[r]
                label = f"{a} {r} {b}   {s}"
                text(d, x, y + 145, label, 10 if len(label) > 22 else 12)
            sheet.save(ROOT / (name + "-all.jpg"), quality=93, subsampling=0)


if __name__ == "__main__":
    main()
