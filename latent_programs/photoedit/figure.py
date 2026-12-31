"""Two paired noun interventions. IDs are for post-hoc illustration only."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from photoedit.model import PhotoEditor, prepare
from photoedit.pairs import paired
from photoedit.photos import ROOT


def main():
    editor = PhotoEditor()
    examples = [(297343, 343315), (95899, 343315)]
    board = Image.new("RGB", (1632, 866), "#f5f4ed")
    draw = ImageDraw.Draw(board)

    def label(x, y, s, size=22, bold=False, color="#173b37"):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text((x, y), s, font=ImageFont.truetype(face, size), fill=color)

    label(32, 18, "Does the noun control the edit?", 40, True)
    label(
        32,
        80,
        "Same color request and same hydrant in both rows. Only the photograph of the sign changes between rows.",
        23,
    )
    for j, s in enumerate(
        (
            "Input pair",
            "Turn the red stop sign blue.",
            "Turn the red fire hydrant blue.",
        )
    ):
        label(32 + 528 * j, 145, s, 25, True)
    traces = []
    for photo, targets in paired(editor.classes):
        key = tuple(t[0] for t in targets)
        if key not in examples:
            continue
        row = examples.index(key)
        src = prepare(photo, editor.book)
        images = [photo]
        commands = []
        for _, command, _, _ in targets:
            rgb, trace = editor.edit(src, command, "relative")
            images.append(Image.fromarray(rgb))
            commands.append(trace)
        y = 195 + row * 332
        for j, picture in enumerate(images):
            board.paste(picture, (32 + 528 * j, y))
        traces.append({"photos": key, "commands": commands})
        label(
            32,
            y + 269,
            (
                "The edit switches from the sign to the hydrant."
                if row == 0
                else "Both instructions change the hydrant. The sign stays red."
            ),
            21,
            True,
            "#155f51" if row == 0 else "#963a1d",
        )
    assert len(traces) == len(examples)
    board.save(ROOT / "pairs.png")
    Path("photoedit/examples.json").write_text(json.dumps(traces, indent=2) + "\n")


if __name__ == "__main__":
    main()
