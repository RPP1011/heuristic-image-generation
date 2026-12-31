"""Illustrative selection after evaluation. All five unselected settings are in the galleries."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from partfirst.checks import frame
from partfirst.plates import WORDS
from partfirst.score import sketch

from .pack import CACHE, OUT


def main():
    train = json.loads(Path("cache/partfirst/train.json").read_bytes())
    poses = np.load(CACHE / "renders.npz")["bank"]
    rows = json.loads((OUT / "novelty.json").read_bytes())["words"]
    names = json.loads((OUT / "joint.json").read_bytes())["blind"]["predictions"]
    examples = ["crab", "butterfly", "helicopter", "dog", "umbrella", "horse"]
    page = Image.new("RGB", (965, 1070), "#f2f4ed")
    draw = ImageDraw.Draw(page)

    def font(size, bold=False):
        return ImageFont.truetype(
            "../docs/fonts/OpenSans-" + ("Bold" if bold else "Regular") + ".ttf", size
        )

    def label(x, y, text, size=15, color="#172e32", bold=True, anchor="lm"):
        draw.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)

    label(24, 33, "Two opposite poses from the same curves", 27)
    label(
        25,
        71,
        "Outer columns show the closest training sketches by ink distance. Labels give the blind model guesses.",
        16,
        "#466360",
        False,
    )
    cols = [231, 390, 549, 708, 867]
    for i, head in enumerate(
        ["Nearest to 1", "Mix 1", "Neutral", "Mix 3", "Nearest to 3"]
    ):
        label(
            cols[i], 116, head, 16, "#08695b" if i in (1, 3) else "#526361", True, "mm"
        )
    for j, w in enumerate(examples):
        y = 140 + 149 * j
        draw.line([21, y - 5, 941, y - 5], fill="#c5d6ce", width=1)
        label(21, y + 60, w.title(), 19)
        label(
            21,
            y + 87,
            "Both named" if w != "horse" else "Both missed",
            13,
            "#08695b" if w != "horse" else "#ae481c",
        )

        def example(i, w=w):
            idx = rows[w][i]["nearest_train"]
            return frame(sketch(train[w][idx])), idx

        left, l = example(1)
        right, r = example(3)
        tiles = poses[WORDS.index(w)]
        labels = [
            f"sample {l + 1}",
            names["1"][w],
            "",
            names["3"][w],
            f"sample {r + 1}",
        ]
        for c, ink in enumerate([left, tiles[1], tiles[0], tiles[3], right]):
            x = cols[c]
            draw.rounded_rectangle((x - 76, y, x + 76, y + 138), 8, fill="white")
            page.paste(
                Image.fromarray(ink).resize((114, 114), Image.Resampling.LANCZOS),
                (x - 57, y + 2),
            )
            label(
                x,
                y + 125,
                labels[c],
                14,
                ("#08695b" if labels[c] == w else "#ae481c")
                if c in (1, 3)
                else "#627670",
                c in (1, 3),
                "mm",
            )
    label(
        22,
        1044,
        "Google Quick, Draw!  /  CC BY 4.0     •     Selected examples from 52 evaluation subjects",
        14,
        "#526563",
        False,
    )
    page.save(OUT / "comparison.png")
    # Same rows and random mixtures as the naming test.
    page = Image.new("RGB", (836, 877), "#f2f4ed")
    draw = ImageDraw.Draw(page)
    label(23, 30, "One bank, four poses", 26)
    label(
        812,
        31,
        "64 subjects  /  29 curves  /  3 bytes per pose",
        15,
        "#08695b",
        True,
        "rm",
    )
    for i, caption in enumerate(["Neutral", "Mix 1", "Mix 2", "Mix 3", "Mix 4"]):
        label(
            211 + 135 * i,
            74,
            caption,
            15,
            "#526563" if i == 0 else "#08695b",
            True,
            "mm",
        )
    for j, w in enumerate(examples):
        y = 91 + 125 * j
        label(20, y + 57, w.title(), 18)
        for k, ink in enumerate(poses[WORDS.index(w)]):
            x = 211 + 135 * k
            draw.rounded_rectangle((x - 64, y, x + 64, y + 117), 7, fill="white")
            page.paste(
                Image.fromarray(ink).resize((114, 114), Image.Resampling.LANCZOS),
                (x - 57, y + 1),
            )
    label(
        21,
        856,
        "Google Quick, Draw!  /  CC BY 4.0    •    Selected examples, including a failed horse",
        14,
        "#526563",
        False,
    )
    page.save(OUT / "poses.png")


if __name__ == "__main__":
    main()
