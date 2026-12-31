"""Display every eight-example trial and its deterministic local edit."""

import io
import json
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from discovery.review import SET, tasks

from .data import ROOT


def run(*, folder=ROOT, title="Distinctive observations"):
    bg = "#f7f7f2"
    ink = "#163c3a"
    paper = Image.new("RGB", (1728, 2134), bg)
    draw = ImageDraw.Draw(paper)

    def text(x, y, words, size=17, bold=False, color=ink):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        draw.text((x, y), words, fill=color, font=font)

    text(34, 21, "Eight examples per word   /   " + title, 35, True)
    text(
        35,
        76,
        "Four frozen seeds per word. Upper row shows the full image. Lower row shows the same scene after moving its largest region.",
        21,
    )
    lookup = {(t[0], s): k for k, (kind, t, s) in tasks().items() if kind == "novel"}
    edits = json.loads((folder / "edits.json").read_bytes())
    for col in range(3):
        for j, s in enumerate(SET["seeds"]):
            text(36 + col * 564 + j * 134, 126, str(s), 18, True)
    with (
        ZipFile(folder / "images.zip") as source,
        ZipFile(folder / "edited.zip") as edited,
    ):
        for i, word in enumerate(SET["lessons"]):
            x = 36 + (i % 3) * 564
            y = 168 + (i // 3) * 322
            draw.line((x, y, x + 530, y), fill="#a8c6c0", width=1)
            text(x, y + 8, word, 20, True)
            for j, s in enumerate(SET["seeds"]):
                k = lookup[word, s]
                assert edits[k]["outside"] == 0 and edits[k]["changed"] > 0
                for row, z in enumerate([source, edited]):
                    im = Image.open(io.BytesIO(z.read(k + ".png")))
                    paper.paste(
                        im.resize((128, 128), Image.Resampling.LANCZOS),
                        (x + j * 134, y + 43 + row * 132),
                    )
    text(600, 1816, "Edit applied to every trial", 23, True)
    text(
        600,
        1866,
        "Move the largest region eight pixels right and six up in subject coordinates.",
        19,
    )
    text(
        600,
        1903,
        "At this scale some moves are hard to see. The archives retain every native pixel.",
        19,
    )
    text(
        600,
        1960,
        "These checks measure where pixels change. They cannot tell us if the word",
        19,
    )
    text(
        600,
        1993,
        "is recognizable or the region corresponds to a persistent physical part.",
        19,
    )
    paper.save(folder / "lessons.png")


if __name__ == "__main__":
    run()
