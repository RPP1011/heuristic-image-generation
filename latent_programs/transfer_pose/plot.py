"""Plot edit overlap by robot from the published measurements."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tree.viewer import NAMES

ink, grey, green, brown = "#142d35", "#47606b", "#036e65", "#9b521e"


def main():
    rows = json.loads(Path("run/pose_interventions.json").read_text())["robots"][2:]
    board = Image.new("RGB", (1160, 630), "white")
    d = ImageDraw.Draw(board)

    def label(x, y, text, size=19, color=ink, bold=False, anchor="lm"):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        d.text(
            (x, y), text, font=ImageFont.truetype(name, size), fill=color, anchor=anchor
        )

    label(30, 43, "Which pixels changed after moving one joint?", 32, bold=True)
    label(
        30,
        91,
        "Overlap with simulator changes, averaged across three new cameras and each robot’s controls",
        20,
        grey,
    )
    label(30, 143, "Hierarchy", 19, green, True)
    label(30, 171, "Independent", 19, brown, True)
    for i, r in enumerate(rows):
        label(30, 224 + 58 * i, NAMES[r["name"]], 19, bold=True)
    for left, t, title in [
        (215, "10", "Current pose"),
        (690, "12", "Two frames ahead"),
    ]:
        label(left, 141, title, 22, bold=True)
        for tick in range(0, 101, 25):
            x = left + tick * 4
            label(x, 177, f"{tick}%", 16, grey, anchor="mm")
            d.line((x, 196, x, 546), fill="#dde6e5")
        for i, r in enumerate(rows):
            for dy, m, c in [(-11, "tree", green), (11, "add", brown)]:
                y = 224 + i * 58 + dy
                value = r["means"][t][m]["change"]
                x = left + 400 * value
                d.rectangle((left, y - 7, x, y + 7), fill=c)
                label(x + 8, y, f"{value:.1%}", 16, c, True)
    label(
        30,
        592,
        "Both methods infer pose from six RGB views using the same previously calibrated movements.",
        19,
        grey,
    )
    board.save(Path(__file__).with_name("results.png"))


if __name__ == "__main__":
    main()
