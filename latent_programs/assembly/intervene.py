"""Measure paired click differences and produce a fixed cross-view intervention panel."""

import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .edits import clicks
from .fetch import ROOT
from .program import WEIGHTS, Vocabulary, points, unpack
from .render import view


def compare(rows):
    idx = np.random.default_rng(441).integers(len(rows), size=(10000, len(rows)))
    out = {}
    for level in ("4", "8", "16", "32"):
        out[level] = {}
        for method, key in [("learned", "nearest_iou"), ("grid", "group_iou")]:
            gain = np.array(
                [
                    r["scores"]["learned"][level]["group_iou"]
                    - r["scores"][method][level][key]
                    for r in rows
                ]
            )
            out[level][method + "_" + key] = {
                "mean_gain": float(gain.mean()),
                "interval": np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
                "wins": int((gain > 0).sum()),
            }
    return out


def panel(rows, model, f):
    examples = []
    im = Image.new("RGB", (1230, 1032), "#fafbf9")
    d = ImageDraw.Draw(im)

    def title(x, y, text, size=17, bold=False):
        d.text(
            (x, y),
            text,
            font=ImageFont.truetype(
                "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
            ),
            fill="#1a373b",
        )

    title(28, 20, "Does the same edit stay on the intended part?", 31, True)
    title(
        28,
        67,
        "Each row uses one 3D selection in both views. Orange indicates the selected surface.",
        18,
    )
    title(
        28,
        96,
        "First six eligible identities. The largest annotated part determines the evaluation click only.",
        17,
    )
    for j in range(2):
        for k, method in enumerate(("Nearby points", "Learned group", "Reference")):
            title(152 + 536 * j + 173 * k, 149, method, 16, True)
    for i, row in enumerate(rows[:6]):
        rid = row["id"]
        ref = f["data"][rid]
        labels = f["seg"][rid]
        q = unpack(bytes.fromhex(row["trace"]["learned"]["hex"]))
        xyz, ids = points(model.decode(q))
        parts = model.groups[ids] // 8
        click = max(
            clicks(ref, labels, xyz, parts),
            key=lambda c: int(np.sum(labels == c["label"])),
        )
        region = parts == click["group"]
        dist = np.sum((xyz - xyz[click["snap"]]) ** 2, 1)
        close = np.zeros(len(xyz), bool)
        close[np.argsort(dist, kind="stable")[: click["count"]]] = True
        y = 184 + 139 * i
        title(27, y + 31, f"ID {rid}", 18, True)
        title(27, y + 60, f"{click['count']} points", 15)
        title(27, y + 82, f"Group {click['group']}", 15)
        for j in range(2):
            for k, (p, mask) in enumerate(
                [(xyz, close), (xyz, region), (ref, labels == click["label"])]
            ):
                pic = view(p, j, mask)[0]
                pic = Image.fromarray(pic).crop((18, 25, 110, 103)).resize((155, 131))
                im.paste(pic, (145 + 536 * j + 173 * k, y))
        examples.append(
            {"id": rid, "hex": row["trace"]["learned"]["hex"], "click": click}
        )
    im.save(ROOT / "edits.png")
    return examples


if __name__ == "__main__":
    rows = json.loads(Path("run/assembly_test.json").read_text())["cases"]
    with np.load(WEIGHTS) as w, h5py.File(ROOT / "test0.h5") as f:
        examples = panel(rows, Vocabulary(w, "learned"), f)
    report = {"gain": compare(rows), "examples": examples}
    print(report["gain"]["4"])
    Path("run/assembly_edits.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
