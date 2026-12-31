"""Show all subjects for the first frozen seed and fixed pair examples."""

import io
import json
import zipfile

from PIL import Image, ImageDraw, ImageFont

from .corpus import OUT


def gallery():
    keys = json.loads((OUT / "key.json").read_text())
    spec = json.loads((OUT / "challenge.json").read_text())
    ids = {(tuple(v["terms"]), v["seed"]): k for k, v in keys.items()}
    out = Image.new("RGB", (1220, 2070), "#f6f4ec")
    d = ImageDraw.Draw(out)

    def text(x, y, s, size):
        d.text((x, y), s, font=ImageFont.load_default(size=size), fill="#163e39")

    text(20, 18, "Words and the images they produce", 32)
    text(
        20,
        67,
        "All 64 original terms    /    Seed 1049    /    No selection by reader score",
        17,
    )
    with zipfile.ZipFile(OUT / "images.zip") as arc:

        def add(key, x, y, side, label):
            im = Image.open(io.BytesIO(arc.read(key + ".png")))
            out.paste(im.resize((side, side), Image.Resampling.LANCZOS), (x, y))
            text(x, y + side + 2, label, 15)

        for i, w in enumerate(spec["words"]):
            add(ids[(w,), 1049], 20 + 149 * (i % 8), 105 + 164 * (i // 8), 136, w)
        text(20, 1436, "All 16 new terms after eight lessons each", 23)
        for i, w in enumerate(spec["lessons"]):
            add(ids[(w,), 1049], 20 + 149 * (i % 8), 1483 + 164 * (i // 8), 136, w)
        text(20, 1827, "First three pairs and their inverses", 23)
        for i, (a, r, b, s) in enumerate(spec["pairs"][:6]):
            add(ids[(a, r, b), s], 20 + 198 * i, 1864, 163, f"{a} {r} {b}")
    out.save(OUT / "gallery.png")


if __name__ == "__main__":
    gallery()
