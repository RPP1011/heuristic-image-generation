"""A diagnostic for the first six single draws with original words, in trial order."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from consensus.data import ROOT as PRIOR
from consensus.generate import vocabulary
from consensus.sites import surface, unpack
from pigments.report import INK, SUB, label, sheet

from .data import ROOT
from .rivals import OTHER, TARGET, UNKNOWN, leader

TEAL = "#116b60"
RUST = "#af4227"


def main():
    rows = json.loads((ROOT / "rival-rows.json").read_bytes())["previous"]
    cases = json.loads((ROOT / "rivals.json").read_bytes())["draws"]
    sources = json.loads((PRIOR / "base-sources.json").read_bytes())
    bank = vocabulary()
    page, pen = sheet(
        1200,
        1476,
        "What reaches the subject?",
        "The first six original single subjects in trial order. The three maps follow the same pose before placement in the scene.",
    )
    for i, (color, title) in enumerate(
        [(TEAL, "On category"), (RUST, "Off category"), ("#98a3a5", "Mask unavailable")]
    ):
        x = 24 + 178 * i
        pen.ellipse((x, 85, x + 12, 97), fill=color)
        label(pen, x + 21, 81, title, 14)
    label(
        pen,
        604,
        81,
        "Map values use category masks after fitting. Missing masks earn no credit.",
        14,
        ink=SUB,
    )
    for x, name in [
        (24, "Previous fit"),
        (164, "Full image"),
        (366, "A   /   54%"),
        (568, "B   /   27%"),
        (770, "C   /   19%"),
        (969, "Coarse weights"),
    ]:
        label(pen, x, 118, name, 16, True)
    with np.load(PRIOR / "sites.npz") as bits, ZipFile(PRIOR / "images.zip") as archive:
        for i, (key, (word, seed, pose)) in enumerate(list(cases.items())[:6]):
            y = 155 + 210 * i
            label(pen, 24, y + 42, word, 17, True)
            label(pen, 24, y + 74, key + "  /  " + str(seed), 14, ink=SUB)
            label(pen, 24, y + 99, "Pose " + str(pose), 14, ink=SUB)
            p = Image.open(BytesIO(archive.read(key + ".png"))).convert("RGB")
            page.paste(p.resize((184, 184), Image.Resampling.LANCZOS), (164, y))
            inside = surface(bank, word, pose - 1)
            hits, known = unpack(bits, "isolated", word, pose - 1, inside)
            meta = sources[word][pose - 1]
            for j, (h, available, uid) in enumerate(
                zip(hits, known, meta["sources"], strict=True)
            ):
                a = np.zeros(inside.shape, "u1")
                a[inside] = np.where(h, 2, 1) if available else 3
                img = Image.fromarray(a)
                img.putpalette([232, 233, 227, 175, 66, 39, 17, 107, 96, 152, 163, 165])
                x = 366 + 202 * j
                pen.rectangle((x, y, x + 183, y + 183), fill="#e8e9e3")
                page.paste(
                    img.convert("RGB").resize((146, 146), Image.Resampling.NEAREST),
                    (x + 19, y + 19),
                )
                label(pen, x + 5, y + 4, uid, 12, ink=INK)
                label(
                    pen,
                    x + 124,
                    y + 165,
                    f"{100 * h.mean():.1f}%" if available else "?",
                    13,
                    True,
                )
            row = rows[word][pose - 1]
            val, name = leader(row)
            items = [
                (word, row[TARGET][0], TEAL),
                (name or "Other labeled", val, RUST),
                ("Unassigned", row[OTHER][0], SUB),
                ("Unknown", row[UNKNOWN][0], "#73858a"),
            ]
            for j, (text, v, color) in enumerate(items):
                t = y + 4 + j * 45
                label(pen, 969, t, text, 14, True, ink=color)
                label(pen, 1112, t, f"{100 * v:.1f}%", 14, True)
                pen.rectangle((969, t + 24, 1163, t + 30), fill="#dfdfd9")
                if v > 0:
                    pen.rectangle(
                        (969, t + 24, 969 + round(194 * v), t + 30), fill=color
                    )
    label(
        pen,
        24,
        1423,
        "Only the largest competing category is shown. Smaller competitors can account for the balance.",
        14,
        ink=SUB,
    )
    label(
        pen,
        24,
        1445,
        "Unassigned includes unmarked regions and samples beyond the image. Unknown marks a missing target mask.",
        14,
        ink=SUB,
    )
    page.save(ROOT / "rivals.png")


if __name__ == "__main__":
    main()
