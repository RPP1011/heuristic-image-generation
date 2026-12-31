"""Display complete, ordered model outputs. No image drives scene inference."""

import io
import json
from zipfile import ZipFile

from PIL import Image

from discovery.review import SET
from pigments.report import label, sheet

from .code import decode
from .data import ROOT
from .field import infer
from .generate import constraints


def demos():
    examples = json.loads((ROOT.parent / "tableau/examples.json").read_text())
    page, draw = sheet(
        1186,
        1316,
        "One scene grid per description",
        "Seed 1049. Each row keeps the same nouns and poses through the first three columns. The last column resamples poses with the setting.",
    )
    for j, name in enumerate(
        [
            "Base description",
            "Size and color",
            "One color changed",
            "Pose coupling · experiment",
        ]
    ):
        label(draw, 24 + 288 * j, 80, name, 16, True)
    for i in range(4):
        y = 115 + i * 298
        label(draw, 24, y, examples[3 * i + 1][0], 14, True)
        for j, v in enumerate([0, 1, 2, 1]):
            p, _ = constraints(
                examples[3 * i + v][0], 1049, mode="light" if j < 3 else "coupled"
            )
            page.paste(Image.fromarray(decode(infer(p))), (24 + 288 * j, y + 25))
    page.save(ROOT / "examples.png")


def load(arc, name):
    return Image.open(io.BytesIO(arc.read(name))).convert("RGB")


def show():
    orders = json.loads((ROOT / "manifest.json").read_text())
    for folder, desc in [(ROOT, "Light"), (ROOT / "coupled", "Coupled draws")]:
        with ZipFile(folder / "images.zip") as arc:
            for kind in ["base", "novel", "pair"]:
                pairs = kind == "pair"
                keys = sorted(
                    (k for k, r in orders.items() if r["kind"] == kind),
                    key=lambda k: (
                        (orders[k]["seed"], orders[k]["terms"])
                        if pairs
                        else (orders[k]["terms"], orders[k]["seed"])
                    ),
                )
                cols = 10 if pairs else 8
                page, pen = sheet(
                    20 + cols * 156,
                    92 + ((len(keys) + cols - 1) // cols) * 179,
                    desc + "   /   " + kind,
                    "All trials, in seed pairs for reversals and groups of four for single words.",
                )
                for i, k in enumerate(keys):
                    r = orders[k]
                    x, y = 13 + 156 * (i % cols), 88 + 179 * (i // cols)
                    page.paste(
                        load(arc, k + ".png").resize(
                            (149, 149), Image.Resampling.LANCZOS
                        ),
                        (x, y),
                    )
                    text = (
                        " ".join(r["terms"])
                        if pairs
                        else r["terms"][0] + "   " + str(r["seed"])
                    )
                    label(pen, x, y + 151, text, min(11, 235 // len(text)), True)
                page.save(folder / (kind + ".jpg"), quality=91)
    rows = json.loads((ROOT / "triples.json").read_text())
    with ZipFile(ROOT / "triples.zip") as arc:
        for j, seed in enumerate(SET["seeds"]):
            page, pen = sheet(
                1576,
                3090,
                "Three subjects   /   " + str(seed),
                "Within each set, base description, size and color, then a green first subject. Titles list subjects in order of introduction.",
            )
            for n, r in enumerate(rows[j::4]):
                x, y = 18 + 388 * (n % 4), 82 + 150 * (n // 4)
                label(
                    pen,
                    x,
                    y,
                    "   /   ".join(e["noun"] for e in r["entities"]),
                    12,
                    True,
                )
                for k, name in enumerate(["plain", "detailed", "green"]):
                    pic = load(arc, f"{n * 4 + j:03d}-{name}.png")
                    page.paste(
                        pic.resize((122, 122), Image.Resampling.LANCZOS),
                        (x + 124 * k, y + 20),
                    )
            page.save(ROOT / f"three-{seed}.jpg", quality=90)


if __name__ == "__main__":
    demos()
    show()
