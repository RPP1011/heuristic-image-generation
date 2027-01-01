"""Read already rendered results and the paper to build comparison sheets."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont

from .studio import save

PAPER = "#f6f3eb"
TYPE = "#20272b"
TEAL = "#006f69"
COPPER = "#984023"
NEW = [
    "Ribbed glass",
    "Cat on a windowsill",
    "Castle and two planets",
    "Teal blouse",
    "Three friends at a café",
    "Two red pandas",
    "Spoon",
    "Portrait with flowers",
]
PREV = [
    "Glasses and shag haircut",
    "Ceramic teacup",
    "Sleeping tabby",
    "Glacial lake",
    "Side profile and braid",
    "Lettered mug",
]


def font(size, bold=True):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def title(d, x, y, value, size, fill=TYPE, anchor="la", bold=True):
    d.text((x, y), value, font=font(size, bold), fill=fill, anchor=anchor)


def fit(image, im, x, y, w, h):
    view = im.copy()
    view.thumbnail((w, h), Image.Resampling.LANCZOS)
    image.paste(view, (x + (w - view.width) // 2, y + (h - view.height) // 2))


def compare(pdf, out, old=False, quantized=True):
    names = PREV if old else NEW
    root = out / "previous" if old else out
    tile = 296
    gap = 8
    width = 1296
    rows = len(names) // 2
    h = tile + 66
    board = Image.new("RGB", (width, 132 + h * rows + 32), PAPER)
    d = ImageDraw.Draw(board)
    title(d, 26, 17, "DreamLite2 and manual scene latents", 34)
    title(
        d,
        26,
        65,
        ("Earlier six" if old else "Remaining eight")
        + " prompts     /     Paired renders use the same pixel dimensions. Previews below are reduced.",
        18,
        TYPE,
        bold=False,
    )
    strips = Image.new("RGB", (1152, 68 + 306 * 2), PAPER)
    pen = ImageDraw.Draw(strips)
    title(pen, 24, 15, "Original token decoder   /   256 × 256 pixels", 26)
    titles = []
    for col in range(2):
        x = 27 + col * 641
        title(d, x, 109, "DREAMLITE2    /    PAPER", 15, COPPER)
        title(
            d,
            x + tile + gap,
            109,
            "MANUAL    /    TOKEN GRID" if quantized else "MANUAL    /    DIRECT",
            15,
            TEAL,
        )
    for n, name in enumerate(names, 1):
        folder = root / str(n)
        info = json.loads((folder / "record.json").read_bytes())
        w, hgt = info["dimensions"]
        file = pdf.extract_image(info["xref"])
        original = Image.open(BytesIO(file["image"])).convert("RGB")
        made = Image.open(
            folder / ("matched.decoded.png" if quantized else "matched.png")
        )
        assert made.size == original.size == (w, hgt)
        assert (
            info["prompt"]
            == json.loads(Path("dream_sample/prompts.json").read_bytes())[
                info["pool_index"]
            ][1]
        )
        dim = f"{w} × {hgt}"
        col = (n - 1) % 2
        x = 27 + col * 641
        y = 138 + h * ((n - 1) // 2)
        for j, img in enumerate([original, made]):
            xx = x + j * (tile + gap)
            d.rectangle((xx, y, xx + tile - 1, y + tile - 1), fill="#e9e5db")
            fit(board, img, xx, y, tile, tile)
        title(d, x, y + tile + 9, f"{n:02d}   {name}", 19)
        title(d, x + tile * 2 + gap, y + tile + 10, dim, 17, TEAL, "ra")
        # Both panels below keep every pixel in the corresponding source.
        wide = w > hgt
        pair = Image.new(
            "RGB",
            (w + 32 if wide else w * 2 + 40, hgt * 2 + 135 if wide else hgt + 98),
            PAPER,
        )
        pp = ImageDraw.Draw(pair)
        for j, img in enumerate([original, made]):
            xx = 16 if wide else 16 + (w + 8) * j
            yy = 40 + (hgt + 35) * j if wide else 40
            title(
                pp,
                xx,
                yy - 29,
                "Manual scene" if j else "DreamLite2",
                17,
                TEAL if j else COPPER,
            )
            pair.paste(img, (xx, yy))
        title(pp, 16, pair.height - 48, name + "    /    " + dim, 16)
        title(
            pp,
            16,
            pair.height - 24,
            "DreamLite2    ·    arXiv 2612.12225v3    ·    Fig. "
            + info["figure"].split(" · ")[0],
            14,
            TYPE,
            bold=False,
        )
        if quantized:
            pair.save(folder / "comparison.png")
        xx = 22 + 280 * ((n - 1) % 4)
        yy = 62 + 306 * ((n - 1) // 4)
        strips.paste(Image.open(folder / "decoded.png"), (xx, yy))
        title(pen, xx, yy + 264, f"{n:02d}   {name}", 15)
        titles.append(info | {"folder": str(folder.relative_to(out))})
    title(
        d,
        28,
        board.height - 32,
        "Source images from DreamLite2, arXiv 2612.12225v3.  Dimensions refer to each image embedded in the paper.",
        15,
        TYPE,
        bold=False,
    )
    board.save(
        root / ("comparison.jpg" if quantized else "direct.jpg"),
        quality=95,
        subsampling=0,
    )
    strips.save(root / "decoder.png")
    return titles


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--paper", type=Path, default=Path("cache/discovery/dreamlite.pdf")
    )
    args = cli.parse_args()
    with fitz.open(args.paper) as doc:
        for old in (True, False):
            compare(doc, args.out, old, False)
        index = compare(doc, args.out) + compare(doc, args.out, True)
    save(args.out / "index.json", index)
