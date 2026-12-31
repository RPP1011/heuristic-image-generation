"""Lay out four Blender renders with triangle and connected-component counts."""

import json

from PIL import Image, ImageDraw

from .fetch import ROOT
from .weight_board import MUTED, PAPER, TEAL, text


def main():
    folder = ROOT / "mesh"
    gallery = Image.new("RGB", (1040, 1110), PAPER)
    d = ImageDraw.Draw(gallery)
    text(d, 24, 20, "From 20 bytes to editable meshes", 33, True)
    text(
        d,
        25,
        75,
        "Blender renders of the exported GLB files. Orange marks the selected part.",
        19,
        False,
        MUTED,
    )
    for i, (stem, title) in enumerate(
        [
            ("table", "Table 545   /   original pose"),
            ("tilted", "Table 545   /   rotate part 0 by −32°"),
            ("heldout_1017", "Held-out 1017"),
            ("heldout_1065", "Held-out 1065"),
        ]
    ):
        x = 24 + 505 * (i % 2)
        y = 120 + 492 * (i // 2)
        info = json.loads((folder / f"{stem}.json").read_text())
        mesh = info["fused"]
        if mesh:
            n = mesh["components"]
            sub = f"OBJ    {mesh['faces']:,} triangles    /    {n} connected {'body' if n == 1 else 'bodies'}"
        else:
            sub = "GLB    Only one of five node transforms changed"
        with Image.open(folder / f"{stem}.png") as image:
            gallery.paste(image.resize((486, 402), Image.Resampling.LANCZOS), (x, y))
        text(d, x, y + 416, title, 20, True, TEAL)
        text(d, x, y + 447, sub, 17, False, MUTED)
    gallery.save(folder / "mesh_preview.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    main()
