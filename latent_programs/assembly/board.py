"""Replay scored 20-byte assemblies at fixed ranks. No model search or fitting."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import render
from .observe import fields, masks
from .program import WEIGHTS, Linear, Vocabulary, hull, points, unpack

ROOT = Path("cache/assembly")
METHODS = ("hull", "example", "linear", "grid", "learned")
COLUMNS = (
    "Visual hull",
    "Retrieved",
    "Linear",
    "Grid",
    "Learned",
    "Reference",
    "Learned",
    "Reference",
)
INK = "#162c36"
MUTED = "#455e68"
ACCENT = "#006957"
LINE = "#cddad9"


def select(cases):
    """Seven evenly spaced order statistics, best first. Break ties by ID."""
    ordered = sorted(cases, key=lambda c: (-c["scores"]["learned"]["iou"], c["id"]))
    ids = np.rint(np.linspace(0, len(ordered) - 1, min(7, len(ordered)))).astype(int)
    return [(int(i + 1), ordered[i]) for i in ids]


def replay(case, reference, training, models):
    pair = masks(reference)
    trace = case["trace"]
    proposals = {
        "hull": hull(pair),
        "example": fields(training[trace["closest_silhouette"]]),
    }
    for name, model in models.items():
        code = unpack(bytes.fromhex(trace[name]["hex"]))
        proposals[name] = model.decode(code)
    # Validate all scores shown against the actual replay, including view 2
    # even though the comparison sheet only displays views 0 and 1.
    targets = [render.view(reference, j) for j in range(3)]
    images = {"reference": [t[0] for t in targets]}
    for name, field in proposals.items():
        xyz, _ = points(field)
        views = [render.view(xyz, j) for j in range(3)]
        overlaps = [
            (a & b).sum() / max(1, (a | b).sum())
            for (_, a), (_, b) in zip(views, targets, strict=True)
        ]
        np.testing.assert_allclose(
            np.mean(overlaps), case["scores"][name]["iou"], atol=1e-6
        )
        images[name] = [img for img, _ in views]
    row = [images[name][0] for name in (*METHODS, "reference")]
    row.extend(images[name][1] for name in ("learned", "reference"))
    return pair, row


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def board(split, report, rows):
    size, stride, first = 152, 194, 304
    x = [first + j * (size + 8) + (20 if j >= 6 else 0) for j in range(8)]
    width = x[-1] + size + 28
    top = 227
    bottom = top + stride * len(rows)
    sheet = Image.new("RGB", (width, bottom + 100), "#fafbf9")
    pen = ImageDraw.Draw(sheet)

    def text(x, y, value, pt=16, bold=False, color=INK, anchor="lt"):
        pen.text((x, y), value, font=font(pt, bold), fill=color, anchor=anchor)

    def center(x, y, value, pt=16, bold=False, color=INK):
        text(x, y, value, pt, bold, color, "mt")

    n = len(report["cases"])
    split_name = "Test" if split == "test" else "Validation"
    text(28, 24, "From two silhouettes to a 3D shape", 35, True)
    text(
        width - 28,
        35,
        f"ShapeNetPart   /   {split_name}   /   {n} shapes",
        18,
        True,
        ACCENT,
        "rt",
    )
    text(
        28,
        78,
        "Seven evenly spaced ranks by silhouette IoU for the learned model, from highest to lowest. Each score averages three unseen camera angles.",
        19,
        False,
        MUTED,
    )
    for a, b, s in [
        (28, first - 20, "INPUT"),
        (x[0], x[5] + size, "VIEW  1     /     29° azimuth, 21° elevation"),
        (x[6], x[7] + size, "VIEW  2     /     146°, −17°"),
    ]:
        text(a, 124, s, 15, True, MUTED)
        pen.line((a, 150, b, 150), fill=LINE, width=2)
    text(28, 164, "Rank", 17, True)
    center(198, 164, "32 × 32 masks", 16, True)
    text(28, 194, f"Mean IoU over {n} shapes", 15, False, MUTED)
    for j, title in enumerate(COLUMNS):
        col = ACCENT if j in (4, 6) else INK
        center(x[j] + size // 2, 164, title, 17, True, col)
        if j < len(METHODS):
            mean = report["summary"]["iou"][METHODS[j]]["mean"]
            center(x[j] + size // 2, 192, f"{mean:.3f}", 18, True, col)
    # A single identical center crop for the entire sheet. Expand if any
    # foreground pixel would be clipped. Scoring always uses all 128 pixels.
    half = 44
    for _, _, _, images in rows:
        for img in images:
            yy, xx = np.nonzero((img != 232).any(axis=2))
            if len(yy):
                extents = np.abs(np.r_[yy, xx] - 63.5)
                half = max(half, min(64, int(np.ceil(extents.max())) + 3))
    crop = (64 - half, 64 - half, 64 + half, 64 + half)
    for i, (rank, case, pair, images) in enumerate(rows):
        y = top + stride * i
        pen.line((28, y - 6, width - 28, y - 6), fill=LINE)
        text(28, y + 48, f"#{rank}", 24, True)
        text(28, y + 85, f"ID {case['id']}", 15, False, MUTED)
        for k, m in enumerate(pair):
            # Arrays index horizontal coordinate first, then ascending Y.
            mask = Image.fromarray(np.where(m.T[::-1], 23, 255).astype(np.uint8))
            a, b = 125 + 78 * k, y + 42
            pen.rectangle((a - 1, b - 1, a + 64, b + 64), outline=LINE)
            sheet.paste(mask.resize((64, 64), Image.Resampling.NEAREST), (a, b))
            center(a + 32, b + 75, ("XY", "ZY")[k], 14, True, MUTED)
        for j, img in enumerate(images):
            a = x[j]
            tile = (
                Image.fromarray(img)
                .crop(crop)
                .resize((size, size), Image.Resampling.BICUBIC)
            )
            sheet.paste(tile, (a, y + 3))
            if j in (4, 6):
                pen.rectangle(
                    (a - 1, y + 2, a + size, y + size + 3), outline=ACCENT, width=2
                )
            if j < len(METHODS):
                score = case["scores"][METHODS[j]]["iou"]
                center(
                    a + size // 2,
                    y + 162,
                    f"{score:.3f}",
                    17,
                    True,
                    ACCENT if j == 4 else INK,
                )
    pen.line((28, bottom - 6, width - 28, bottom - 6), fill=LINE, width=2)
    text(
        28,
        bottom + 15,
        "Linear, grid and learned shapes each use a 20-byte program. The retrieved shape is the closest silhouette match in the training set.",
        17,
        False,
        INK,
    )
    text(
        28,
        bottom + 49,
        f"Every render uses 2,048 points. Images share a {2 * half} × {2 * half} center crop. Higher IoU means more overlap with the reference silhouette.",
        16,
        False,
        MUTED,
    )
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", action="store_true", help="use the validation report")
    args = parser.parse_args()
    split = "val" if args.val else "test"
    report = json.loads(Path(f"run/assembly_{split}.json").read_text())
    with np.load(WEIGHTS, allow_pickle=False) as weights:
        models = {k: Vocabulary(weights, k) for k in ("grid", "learned")}
        models["linear"] = Linear(weights)
    rows = []
    with (
        h5py.File(ROOT / f"{split}0.h5", "r") as query,
        h5py.File(ROOT / "train0.h5", "r") as train,
    ):
        for rank, case in select(report["cases"]):
            ref = query["data"][case["id"]]
            pair, images = replay(case, ref, train["data"], models)
            rows.append((rank, case, pair, images))
    dest = ROOT / ("comparison_val.png" if args.val else "comparison.png")
    board(split, report, rows).save(dest)
    print(dest, [(rank, case["id"]) for rank, case, _, _ in rows])


if __name__ == "__main__":
    main()
