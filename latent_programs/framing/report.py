"""Whole image measurements, placement invariants and galleries."""

import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backdrops import mean
from discovery.geometry import decode, matrix
from discovery.hidden import interval
from discovery.review import SET, tasks
from quality.report import LABELS, collect, sheet
from referents.placement import analyze

from . import generate, opposite
from .diagnosis import compare
from .generate import ROOT, radii
from .scale import area, reframe

MODELS = (mean, opposite, generate)
FIELDS = [
    "correct",
    "opposite",
    "separation",
    "offset",
    "outside",
    "sites",
    "smaller",
    "larger",
    "absolute_log2_ratio",
    "fourfold",
    "overlap_pixels",
    "overlap_fraction",
]


def mask(group):
    cells = np.zeros((256, 256), "uint8")
    for p in group["parts"]:
        if p["opacity"] >= 16:
            x, y = p["x"] + 126, p["y"] + 126
            cells[y : y + 4, x : x + 4] = 1
    m = matrix(group)[:2]
    m[:, 2] -= m[:, :2] @ np.float32([127.5, 127.5]) + 0.5
    return cv2.warpAffine(cells, m, (256, 256), flags=cv2.INTER_NEAREST)


def measure(z, relation):
    groups = z["groups"][1:]
    a, b = map(mask, groups)
    overlap = int((a & b).sum())
    return [
        *analyze(z, relation),
        *compare(*map(area, groups)),
        overlap,
        float(overlap / min(a.sum(), b.sum())),
    ]


def checks(batch):
    cv2.setNumThreads(1)
    result = {}
    with ExitStack() as stack:
        arcs = [stack.enter_context(ZipFile(m.ROOT / "images.zip")) for m in MODELS]
        for seed, pair in batch:
            snapshots = []
            for key, terms in pair:
                a, r, b = terms
                original = mean.plan(" ".join(terms), seed)
                old = original["groups"]
                row = []
                symmetric = []
                for arc, sign in zip(arcs, [0, -1, 1], strict=True):
                    z = {**original, "groups": [g.copy() for g in old]}
                    if sign:
                        reframe(z["groups"][1:], [radii()[a], radii()[b]], sign)
                    for before, now in zip(old, z["groups"], strict=True):
                        assert before["parts"] == now["parts"]
                        assert all(
                            before[k] == v
                            for k, v in now.items()
                            if k not in ("x", "y", "width", "height")
                        )
                    assert z["groups"][0] == old[0]
                    assert all(
                        old[1][k] - old[2][k] == z["groups"][1][k] - z["groups"][2][k]
                        for k in ("x", "y")
                    )
                    img = np.array(Image.open(io.BytesIO(arc.read(key + ".png"))))
                    assert np.array_equal(decode(z), img)
                    row.append(measure(z, r))
                    for g in z["groups"][1:]:
                        del g["x"], g["y"]
                    symmetric.append(z)
                snapshots.append(symmetric)
                result[key] = row
            assert len(snapshots) == 2 and snapshots[0] == snapshots[1]
    return result


def analyze_all():
    jobs = defaultdict(list)
    old = json.loads((mean.ROOT / "manifest.json").read_text())
    others = [json.loads((m.ROOT / "manifest.json").read_text()) for m in MODELS[1:]]
    for key, (kind, terms, seed) in tasks().items():
        if kind == "pair":
            jobs[seed].append((key, terms))
        else:
            assert all(old[key] == m[key] for m in others)
    pairs = list(jobs.items())
    rows = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(
            checks, [pairs[i : i + 4] for i in range(0, len(pairs), 4)]
        ):
            rows.update(result)
    units = np.array([[rows[key] for key, _ in pair] for _, pair in pairs])
    flat = units.reshape(-1, 3, len(FIELDS))
    x = units.mean(1)
    report = {
        "methods": ["baseline", "opposite", "transfer"],
        "fields": FIELDS,
        "same_except_xy": len(pairs),
        "means": interval(x),
        "transfer_minus": interval(x[:, [-1]] - x),
        "outside_cases": (flat[:, :, 4] > 0).sum(0).tolist(),
        "overlap_cases": (flat[:, :, 10] > 0).sum(0).tolist(),
        "max_occlusion": flat[:, :, 11].max(0).tolist(),
        "correct": flat[:, :, 0].sum(0).tolist(),
    }
    (ROOT / "geometry.json").write_text(json.dumps(report, indent=1) + "\n")
    (ROOT / "geometry-rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(
        "area and occlusion",
        x.mean(0),
        report["overlap_cases"],
        report["outside_cases"],
        flush=True,
    )


def galleries():
    lookup = {(tuple(t), s): k for k, (kind, t, s) in tasks().items() if kind == "pair"}
    with ExitStack() as stack:
        arcs = [stack.enter_context(ZipFile(m.ROOT / "images.zip")) for m in MODELS]
        im = Image.new("RGB", (1634, 1850), "#f4f2ec")
        draw = ImageDraw.Draw(im)

        def label(x, y, text, size):
            draw.text(
                (x, y), text, fill="#123933", font=ImageFont.load_default(size=size)
            )

        label(
            18,
            12,
            "Changing the scale of a pair    /    First six pairs and their reversals",
            26,
        )
        for col in range(2):
            for j, title in enumerate(
                ["Earlier", "Opposite correction", "Gesture size"]
            ):
                label(18 + col * 810 + 266 * j, 52, title, 18)
        for i, (a, r, b, s) in enumerate(SET["pairs"][:12]):
            key = lookup[(a, r, b), s]
            x = 18 + 810 * (i % 2)
            y = 84 + 294 * (i // 2)
            label(x, y, f"{key}    /    {a} {r} {b}    /    {s}", 16)
            for j, arc in enumerate(arcs):
                im.paste(
                    Image.open(io.BytesIO(arc.read(key + ".png"))),
                    (x + 266 * j, y + 23),
                )
        im.save(ROOT / "native.png")
        for model, arc in zip(MODELS[1:], arcs[1:], strict=True):
            for i in range(4):
                selected = SET["pairs"][50 * i : 50 * i + 50]
                items = [
                    (lookup[(a, r, b), s], f"{a} {r} {b} / {s}")
                    for a, r, b, s in selected
                ]
                sheet(
                    arc,
                    items,
                    9,
                    6,
                    225,
                    f"Reversals   /   {25 * i + 1} to {25 * i + 25} of 100",
                ).save(model.ROOT / f"pairs-{i}.png")
            report = {"fields": LABELS, "groups": collect(model.ROOT, mean.ROOT)}
            (model.ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    galleries()
    analyze_all()
