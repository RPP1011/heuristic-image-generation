"""Fixed prompts at native scale, and all originals, lessons and reversals."""

import json
from zipfile import ZipFile

from PIL import Image

from confluence.code import decode
from confluence.gallery import load
from confluence.studio import EXAMPLES
from pigments.report import label, sheet

from .data import MODES as OPTIONS
from .data import ROOT
from .generate import plan

NAMES = ["Prior", "Local contour", "Aligned votes", "Change leader"]


def demos():
    page, draw = sheet(
        1186,
        1316,
        "Can other views repair the outline?",
        "Seed 1049. Within each row the pose group, direction and color requests stay fixed. Every image uses the same decoder.",
    )
    for j, name in enumerate(NAMES):
        label(draw, 24 + 288 * j, 80, name, 16, True)
    for i, text in enumerate(EXAMPLES):
        y = 115 + 298 * i
        label(draw, 24, y, text, 14, True)
        for j, mode in enumerate(OPTIONS):
            page.paste(
                Image.fromarray(decode(plan(text, 1049, mode=mode))),
                (24 + 288 * j, y + 25),
            )
    page.save(ROOT / "examples.png")


def compare():
    folders = [ROOT.parent / "harmonics", ROOT / "local", ROOT / "aligned", ROOT]
    refs = json.loads((ROOT / "manifest.json").read_text())
    keys = sorted(refs)[:6]
    page, pen = sheet(
        1186,
        1912,
        "Six consecutive prompts",
        "First six frozen trial IDs. No ranking or selection by appearance.",
    )
    for j, (d, name) in enumerate(zip(folders, NAMES, strict=True)):
        label(pen, 24 + j * 288, 82, name, 16, True)
        with ZipFile(d / "images.zip") as arc:
            for i, k in enumerate(keys):
                t = refs[k]
                y = 114 + i * 298
                if j == 0:
                    label(
                        pen,
                        24,
                        y,
                        k
                        + "   /   "
                        + " ".join(t["terms"])
                        + "   /   seed "
                        + str(t["seed"]),
                        14,
                        True,
                    )
                page.paste(load(arc, k + ".png"), (24 + 288 * j, y + 25))
    page.save(ROOT / "native.png")


def show():
    orders = json.loads((ROOT / "manifest.json").read_text())
    for folder, desc in zip(
        [ROOT / "local", ROOT / "aligned", ROOT], NAMES[1:], strict=True
    ):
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


if __name__ == "__main__":
    demos()
    compare()
    show()
