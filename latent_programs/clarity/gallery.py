"""Local development viewer. Keep all photos out of the repository."""

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from clarity.draw import ROOT


def encode(record):
    image = Image.open(record["path"])
    image.thumbnail((386, 386), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    image.save(data, "WEBP", quality=90)
    return "data:image/webp;base64," + base64.b64encode(data.getvalue()).decode()


def comparison(views):
    board = Image.new("RGB", (1392, 944), "#f8f7f2")
    draw = ImageDraw.Draw(board)

    def text(x, y, s, size, bold=False, color="#17362f"):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        draw.text((x, y), s, font=font, fill=color)

    text(26, 19, "What the detector gained and lost", 39, True)
    text(
        26,
        80,
        "A pass checks the generated layout. It can miss errors in the prompt interpretation, such as a book above a bench.",
        22,
    )
    text(28, 150, "Scene", 20, True)
    for j, (name, variant) in enumerate(
        [("Original", "baseline"), ("Revised", "framed")]
    ):
        y = 198 + 365 * j
        text(27, y + 118, name, 23, True)
        text(27, y + 157, "97 / 240" if variant == "baseline" else "116 / 240", 19)
        for i, idx in enumerate([58, 133, 236, 213]):
            x = 165 + 302 * i
            r = views[idx][variant]
            s = r["text"].removeprefix("catalog view showing ")
            if not j:
                first, _, second = s.partition(" above ")
                text(x, 132, first, 18, True)
                if second:
                    text(x, 156, "above " + second, 18, True)
            image = Image.open(r["path"]).resize((291, 291), Image.Resampling.LANCZOS)
            board.paste(image, (x, y))
            text(
                x,
                y + 303,
                "Pass" if r["exact"] else "Miss",
                19,
                True,
                "#176452" if r["exact"] else "#a1402b",
            )
    board.save(ROOT / "comparison.png")


if __name__ == "__main__":
    views = {}
    for line in Path("run/clarity_fresh.jsonl").read_text().splitlines():
        record = json.loads(line)
        views.setdefault(record["id"], {})[record["variant"]] = record
    comparison(views)
    for pair in views.values():
        for record in pair.values():
            record["src"] = encode(record)
    source = Path(__file__).with_name("viewer.html").read_text()
    payload = json.dumps(list(views.values()), separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (ROOT / "gallery.html").write_text(source.replace("/*VIEWS*/null", payload))
