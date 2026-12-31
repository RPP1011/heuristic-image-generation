"""Reproduce the generated intervention strip and ranked held-out edit examples."""

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .contact import RESULT
from .fetch import ROOT
from .program import WEIGHTS, Vocabulary, points, unpack
from .render import view
from .replay import apply


def heading(image, x, y, label, n=16, bold=False):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", n)
    ImageDraw.Draw(image).text((x, y), label, fill="#18373b", font=font, anchor="lt")


def demonstration(model):
    row = json.loads(RESULT.read_text())["rows"][5]
    q = unpack(bytes.fromhex(row["attach"]))
    image = Image.new("RGB", (910, 690), "#f6f8f7")
    heading(image, 25, 20, "One generated shape, three views", 29, True)
    heading(
        image,
        25,
        70,
        "Draw 06 · A single selection is reused across all three cameras.",
        18,
    )
    for i, (name, piece, shift) in enumerate(
        [("Original", None, None), ("Recolor", 2, None), ("Move +¼ X", 2, [8, 0, 0])]
    ):
        strip, trace = apply(model, q, [], None, piece, shift)
        y = 110 + i * 177
        heading(image, 24, y + 60, name, 18, True)
        if piece is not None:
            heading(image, 24, y + 90, f"{trace['selected_points']} points", 16)
        for j in range(3):
            tile = (
                Image.fromarray(strip[:, 128 * j : 128 * (j + 1)])
                .crop((14, 26, 114, 102))
                .resize((224, 170))
            )
            image.paste(tile, (195 + j * 230, y))
    heading(
        image,
        25,
        652,
        "The top group is defined by geometry. The displacement is a manual command.",
        16,
    )
    image.save(ROOT / "move.png")


def ranked(model):
    import h5py

    from .replicate import REPORT, groups, selections

    rows = json.loads(REPORT.read_text())["cases"]

    def gain(r):
        return np.mean(r["pixels"]["cut"]) - np.mean(r["pixels"]["bands"])

    rows.sort(key=gain, reverse=True)
    im = Image.new("RGB", (1410, 1150), "#f6f8f7")
    heading(im, 28, 18, "Which pixels changed in the new views?", 30, True)
    heading(
        im,
        28,
        65,
        "Seven equally spaced ranks by improvement over equal-count bands. The same 3D click selects each orange region.",
        18,
    )
    heading(
        im,
        28,
        98,
        "Scores show the change in overlap with the largest labeled part, averaged across three cameras. Two views shown.",
        18,
    )
    for j in range(2):
        for k, name in enumerate(
            ["Original tree", "Equal count", "Adaptive cut", "Reference"]
        ):
            heading(im, 154 + j * 629 + k * 151, 153, name, 16, True)
    with h5py.File(ROOT / "test0.h5") as f:
        for i, rank in enumerate(np.rint(np.linspace(0, len(rows) - 1, 7)).astype(int)):
            row = rows[rank]
            rid = row["id"]
            xyz, ids = points(model.decode(unpack(bytes.fromhex(row["trace"]["hex"]))))
            pick = selections(xyz, groups(xyz, model.groups[ids]), row["query"]["snap"])
            ref = f["data"][rid]
            target = f["seg"][rid] == row["query"]["label"]
            y = 185 + 136 * i
            heading(im, 24, y + 21, f"ID {rid}", 18, True)
            heading(im, 24, y + 51, f"Rank {rank + 1}")
            heading(im, 24, y + 81, f"{gain(row):+.3f}", 18, True)
            for j in range(2):
                for k, (cloud, mask) in enumerate(
                    [
                        (xyz, pick["tree"]),
                        (xyz, pick["bands"]),
                        (xyz, pick["cut"]),
                        (ref, target),
                    ]
                ):
                    tile = (
                        Image.fromarray(view(cloud, j, mask)[0])
                        .crop((20, 25, 108, 103))
                        .resize((145, 128))
                    )
                    im.paste(tile, (142 + j * 629 + k * 151, y))
    im.save(ROOT / "new_edits.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", action="store_true")
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    demonstration(model)
    if args.references:
        ranked(model)
