"""Native-size detail check of the first six IDs, grouped by task for readability."""

import io
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from discovery.review import tasks

from .generate import ROOT


def main():
    sheet = Image.new("RGB", (6 * 266 + 30, 3 * 298 + 76), "#f4f2ec")
    draw = ImageDraw.Draw(sheet)

    def write(x, y, label, size):
        draw.text((x, y), label, font=ImageFont.load_default(size=size), fill="#123933")

    write(20, 10, "First six scenes   /   Native resolution", 23)
    jobs = tasks()
    keys = sorted(
        list(jobs)[:6], key=lambda k: ["base", "novel", "pair"].index(jobs[k][0])
    )
    for j, k in enumerate(keys):
        _, terms, seed = jobs[k]
        write(20 + j * 266, 45, f"{k}    {' '.join(terms)}   /   {seed}", 14)
    for i, (folder, title) in enumerate(
        [
            (Path("run/quality"), "Previous generator"),
            (ROOT, "Learned contours and context"),
            (ROOT / "focus", "Same subjects with defocused context"),
        ]
    ):
        y = 77 + i * 298
        write(20, y, title, 17)
        with zipfile.ZipFile(folder / "images.zip") as arc:
            for j, key in enumerate(keys):
                im = Image.open(io.BytesIO(arc.read(key + ".png")))
                assert im.size == (256, 256)
                sheet.paste(im, (20 + j * 266, y + 26))
    sheet.save(ROOT / "native.png")


if __name__ == "__main__":
    main()
