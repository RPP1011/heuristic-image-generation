"""Plot frozen per-robot metrics without redistributing simulator assets."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tree.viewer import NAMES


def plot():
    rows = json.loads(Path("run/passive_results.json").read_text())["robots"][2:]
    out = Image.new("RGB", (1240, 784), "#f5f8f8")
    d = ImageDraw.Draw(out)
    ink = "#16353c"
    muted = "#496970"

    def text(x, y, label, n=20, color=ink, bold=False):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", n)
        d.text((x, y), label, font=font, fill=color, anchor="lm")

    d.rectangle((0, 0, 1240, 127), fill=ink)
    text(40, 32, "PASSIVE MOTION    /    SIX TEST CLIPS", 16, "#a4e6cc", True)
    text(40, 80, "Does motion history identify an editable part?", 37, "white", True)
    keys = [
        ("recent", "Last frame pair", "#859da7"),
        ("space", "Spatial groups", "#bf5420"),
        ("part", "Full history", "#007868"),
    ]
    for j, (_, title, c) in enumerate(keys):
        x = 236 + j * 310
        d.rectangle((x, 156, x + 22, 170), fill=c)
        text(x + 33, 163, title, 19, c, True)
    text(230, 217, "Motion error (mm) ↓", 22, ink, True)
    text(726, 217, "3D part overlap ↑", 22, ink, True)
    for i, r in enumerate(rows):
        y = 250 + 80 * i
        text(40, y + 30, NAMES[r["name"]], 20, ink, True)
        for j, (method, _, color) in enumerate(keys):
            for x, key, scale in [(230, "moving", 14), (726, "group", 710)]:
                v = r["scores"][method][key]
                top = y + 20 * j
                end = x + scale * v
                d.rectangle([x, top, end, top + 11], fill=color)
                text(
                    end + 10,
                    top + 5,
                    f"{v:.1f}" if key == "moving" else f"{v:.2f}",
                    16,
                    color,
                    True,
                )
        d.line((40, y + 65, 1200, y + 65), fill="#dce6e7")
    text(
        40,
        748,
        "All three methods use the same group count per robot. Overlap measures one center click per moving part.",
        18,
        muted,
    )
    out.save(Path(__file__).with_name("results.png"))


if __name__ == "__main__":
    plot()
