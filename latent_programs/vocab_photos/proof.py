"""Render raw subtrees in a normalized test frame with the regular Python compiler."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tabby.program import render
from vocab_posters.proof import frame

from .build import entries


def sheet(out):
    data = entries()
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
        f"{len(data)} photo-derived subject templates",
        fill="#113940",
        font=heading,
    )
    draw.text(
        (margin, 41),
        "COCO training polygons with fitted color regions and local shading. Each subject passes through the shared decoder.",
        fill="#3c5662",
        font=font,
    )
    for i, (name, item) in enumerate(data.items()):
        x = margin + i % cols * tile
        y = title + i // cols * (tile + 25)
        rgb = render(frame(item["scene"]))
        im.paste(Image.fromarray(rgb).resize((tile - 5, tile - 5)), (x, y))
        draw.text(
            (x + 2, y + tile - 4), name.replace("_", " "), fill="#15373b", font=font
        )
    out = Path(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    im.save(out)


if __name__ == "__main__":
    sheet(sys.argv[1] if len(sys.argv) > 1 else "run/vocab_photos/subjects.png")
