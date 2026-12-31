"""Replay the three missing edits, one regression and a central click."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import locked, resolve
from . import view3d as v
from .anchor_eval import CACHE, OUT, TINT
from .anchor_replay import GRAY, GREEN, PAPER, heat, load, paste, text
from .transfer import footprint


def main():
    data = json.loads(OUT.read_text())["scenes"]
    pairs = json.loads(Path("run/motion_pair.json").read_text())["scenes"]
    cases = [(1, 0, 2), (4, 4, 8), (6, 2, 8), (7, 4, 5), (7, 3, 8)]
    im = Image.new("RGB", (1336, 1185), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 27, 22, "What changes when we specify a second point?", 32, True)
    text(
        d,
        28,
        77,
        "Both commands tint 64 codes. Yellow rings mark simulated clicks and the target. Orange shows the change in RGB.",
        19,
    )
    for j, name in enumerate(
        [
            "First click",
            "Second click",
            "One click",
            "Its footprint",
            "Two clicks",
            "Its footprint",
        ]
    ):
        text(d, 218 + 184 * j, 132, name, 18, True, GREEN)
    for n, (i, k, j) in enumerate(cases):
        y = 167 + 195 * n
        rec = data[i]
        scene, o, r, cams = load(i, rec)
        src = [cams[t] for t in v.SOURCE]
        click = pairs[i]["clicks"][k]
        row = next(q for q in pairs[i]["rows"] if q["query"] == k and q["view"] == j)
        truth = next(
            q["target"] for q in rec["rows"] if q["query"] == k and q["view"] == j
        )
        paths = [rec["traces"][k]["paths"]["front"], click["paths"]["paired"]]
        base, edits = locked.draw(
            scene.base, o, r, src, cams[j], [scene.select(p) for p in paths], TINT
        )
        text(d, 26, y + 12, rec["class"].capitalize(), 19, True)
        text(d, 26, y + 45, f"00 + {click['view']:02d}  →  {j:02d}", 17, False, GRAY)
        for m, (c, marker) in enumerate(
            [(0, click["first"]), (click["view"], click["second"])]
        ):
            a = resolve.render(scene.base, o, r, src, cams[c])[0]
            paste(im, (218 + 184 * m, y), a, marker, 178)
        for m, (key, edit) in enumerate(zip(["front", "paired"], edits, strict=True)):
            metric = footprint(base, edit, np.array(truth))
            for stat in ("error", "fraction"):
                np.testing.assert_allclose(metric[stat], row["scores"][key][stat])
            paste(im, (586 + 368 * m, y), edit, size=178)
            paste(im, (770 + 368 * m, y), heat(base, edit), truth, 178)
            label = "invisible" if metric["xy"] is None else f"{metric['error']:.1f} px"
            text(
                d,
                26,
                y + 92 + m * 31,
                ["One", "Two"][m] + "     " + label,
                17,
                True,
                GREEN if m else GRAY,
            )
    text(
        d,
        27,
        1152,
        "Selected cases include a regression on the battery and all three previously invisible edits. The last tint barely reaches the visibility threshold.",
        16,
        False,
        GRAY,
    )
    im.save(CACHE / "pairs.png")


if __name__ == "__main__":
    main()
