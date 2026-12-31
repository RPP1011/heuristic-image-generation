"""Render cases spaced by silhouette advantage, including both extremes."""

import json

import h5py
import numpy as np
from PIL import Image, ImageDraw

from . import part_words, range_program
from .fetch import ROOT
from .local import FILE, Local
from .partition import partition
from .program import WEIGHTS, Linear, points, unpack
from .range_study import REPORT, halves, overlap, rendered
from .render import view
from .weight_board import MUTED, OCHRE, PAPER, TEAL, text


def main():
    rows = json.loads(REPORT.read_text())["cases"]

    def gain(r):
        return r["scores"]["exact"]["iou"] - r["scores"]["linear"]["iou"]

    rows.sort(key=gain)
    with np.load(WEIGHTS) as w:
        linear = Linear(w)
    with np.load(FILE) as w:
        model = Local(w)
    im = Image.new("RGB", (1432, 1370), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 32, 22, "Held-out views and the visible edit", 34, True)
    text(
        d,
        32,
        75,
        "Seven evenly spaced ranks by silhouette gain over PCA. Orange marks the target or the region selected by one click.",
        20,
        False,
        MUTED,
    )
    for j, name in enumerate(
        ["Scoring surface", "PCA", "Coarse bounds", "Exact bounds"]
    ):
        text(d, 292 + 312 * j, 121, name, 21, True, TEAL, "mt")
    with h5py.File(ROOT / "test0.h5") as f:
        for k, rank in enumerate(np.rint(np.linspace(0, len(rows) - 1, 7)).astype(int)):
            r = rows[rank]
            y = 155 + 165 * k
            i = r["id"]
            text(d, 26, y + 30, f"#{i}", 20, True)
            text(
                d,
                26,
                y + 64,
                f"{gain(r):+.1%}",
                19,
                True,
                TEAL if gain(r) > 0 else OCHRE,
            )
            text(d, 26, y + 93, f"Rank {rank + 1}", 15, False, MUTED)
            codes = {key: bytes.fromhex(v) for key, v in r["codes"].items()}
            clouds = {
                "ref": f["data"][i][halves(i)[1]],
                "linear": points(linear.decode(unpack(codes["linear"])))[0],
                "coarse": model.decode(part_words.unpack(codes["coarse"]))[0],
                "exact": range_program.decode(model, codes["exact"])[0],
            }
            target = f["seg"][i][halves(i)[1]] == r["label"]
            a, b = rendered(clouds["ref"], target)
            for j, (key, xyz) in enumerate(clouds.items()):
                x = 141 + 312 * j
                if key == "ref":
                    selected = target
                    legend = "Reference"
                else:
                    scores = r["scores"][key]
                    selected = partition(xyz) == scores["band"]
                    m, p = rendered(xyz, selected)
                    np.testing.assert_allclose(overlap(a, m), scores["views"])
                    np.testing.assert_allclose(overlap(b, p), scores["edits"])
                    legend = f"Shape {scores['iou']:.1%}    Edit {scores['paint']:.1%}"
                for v in range(2):
                    patch = Image.fromarray(view(xyz, v, selected)[0]).crop(
                        (14, 21, 114, 107)
                    )
                    im.paste(
                        patch.resize((150, 129), Image.Resampling.NEAREST),
                        (x + 152 * v, y),
                    )
                text(d, x + 151, y + 134, legend, 16, False, MUTED, "mt")
    text(
        d,
        32,
        1327,
        "Two of three views shown. Scores average all three cameras. All model programs use 20 bytes per object.",
        19,
    )
    im.save(ROOT / "local_comparison.png")


if __name__ == "__main__":
    main()
