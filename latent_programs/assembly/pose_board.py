"""Render diagnostic pairs at fixed ranks using saved pose estimates."""

import json

import h5py
import numpy as np
from PIL import Image, ImageDraw

from .fetch import ROOT
from .partition import partition
from .pose_transfer import REPORT
from .program import WEIGHTS, Vocabulary, points, unpack
from .render import view
from .rotate_data import split
from .rotor import unpack_rotation
from .weight_board import MUTED, PAPER, text


def main():
    rows = json.loads(REPORT.read_text())["cases"]
    rows.sort(key=lambda r: r["views"]["refine"]["angle"])
    im = Image.new("RGB", (1310, 1110), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 28, 21, "Can the selected part follow an unknown rotation?", 31, True)
    text(
        d,
        28,
        78,
        "Seven ranks by full rotation error. Each pair shows the same edit from two cameras.",
        19,
    )
    text(
        d,
        28,
        110,
        "The reference shows the intended segment on separate surface samples. Orange marks the edit.",
        18,
        False,
        MUTED,
    )
    for i, name in enumerate(
        ["Original code", "Signed axes", "Refined pose", "Reference"]
    ):
        text(d, 295 + 285 * i, 163, name, 19, True, anchor="mt")
    with np.load(WEIGHTS) as w, h5py.File(ROOT / "test0.h5") as f:
        model = Vocabulary(w, "learned")
        for j, rank in enumerate(np.rint(np.linspace(0, len(rows) - 1, 7)).astype(int)):
            r = rows[rank]
            i = r["id"]
            src = points(model.decode(unpack(bytes.fromhex(r["hex"]))))[0]
            select = partition(src) == r["views"]["refine"]["piece"]
            pts = f["data"][i]
            t = split(i, pts)
            ref = pts[t.reference_ids] @ t.rotation
            label = f["seg"][i][t.reference_ids] == r["clicks"][0]["label"]
            y = 204 + j * 128
            text(d, 25, y + 12, f"ID {i}", 18, True)
            text(d, 25, y + 44, f"Pose {r['views']['refine']['angle']:.1f}°", 15)
            text(d, 25, y + 71, f"Up {r['views']['refine']['up']:.1f}°", 15)
            methods = [
                (src @ unpack_rotation(bytes.fromhex(r["pose"][k])), select)
                for k in ("world", "axes", "refine")
            ]
            for k, (p, s) in enumerate([*methods, (ref, label)]):
                for v in range(2):
                    tile = (
                        Image.fromarray(view(p, v, s)[0])
                        .crop((18, 21, 110, 107))
                        .resize((127, 119))
                    )
                    im.paste(tile, (165 + 285 * k + 130 * v, y))
    im.save(ROOT / "pose.png")


if __name__ == "__main__":
    main()
