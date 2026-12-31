"""Evidence for all 100 reversals. Keep every tested condition and scene."""

import io
import json
from collections import defaultdict
from contextlib import ExitStack
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from discovery.hidden import interval
from discovery.review import SET, tasks
from framing.report import FIELDS
from quality.report import LABELS, collect, sheet

from .data import ROOT
from .place import MODES
from .render import MODELS

TITLES = ("Gesture size", "Mean layout", "Shuffled", "Joint layout")


def diagnostics():
    records = json.loads((ROOT / "rows.json").read_text())
    groups = defaultdict(list)
    for key, (kind, terms, s) in tasks().items():
        if kind == "pair":
            groups[s].append(key)
    assert len(groups) == 100 and len(records) == 200
    vals = []
    for a, b in groups.values():
        for mode in MODES:
            assert records[a][mode]["except_xy"] == records[b][mode]["except_xy"]
        vals.append([[records[k][m]["values"] for m in MODES] for k in (a, b)])
    x = np.array(vals, float)
    units = x.mean(1)
    report = {
        "fields": FIELDS,
        "methods": MODES,
        "unchanged_except_translation": len(groups),
        "means": interval(units),
        "joint_minus": interval(units[:, [-1]] - units[:, :-1]),
        "outside_cases": (x[..., 4] > 0).sum((0, 1)).tolist(),
        "overlap_cases": (x[..., 10] > 0).sum((0, 1)).tolist(),
        "substantial_overlap": (x[..., 11] > 0.25).sum((0, 1)).tolist(),
        "max_overlap": x[..., 11].max((0, 1)).tolist(),
        "correct": x[..., 0].sum((0, 1)).tolist(),
    }
    (ROOT / "geometry.json").write_text(json.dumps(report, indent=1) + "\n")
    print(
        np.round(units.mean(0), 4),
        {
            k: report[k]
            for k in (
                "outside_cases",
                "overlap_cases",
                "substantial_overlap",
                "max_overlap",
                "correct",
            )
        },
        flush=True,
    )


def native(arcs, lookup):
    im = Image.new("RGB", (2184, 1850), "#f4f2ec")
    draw = ImageDraw.Draw(im)

    def text(x, y, msg, size):
        draw.text((x, y), msg, fill="#123933", font=ImageFont.load_default(size=size))

    text(
        18,
        12,
        "Learning where two subjects fit    /    First six pairs and their reversals",
        26,
    )
    for col in range(2):
        for j, caption in enumerate(TITLES):
            text(18 + col * 1088 + 266 * j, 52, caption, 18)
    for i, (a, r, b, s) in enumerate(SET["pairs"][:12]):
        key = lookup[(a, r, b), s]
        x = 18 + 1088 * (i % 2)
        y = 84 + 294 * (i // 2)
        text(x, y, f"{key}    /    {a} {r} {b}    /    {s}", 16)
        for j, arc in enumerate(arcs):
            im.paste(
                Image.open(io.BytesIO(arc.read(key + ".png"))), (x + 266 * j, y + 23)
            )
    im.save(ROOT / "native.png")


def galleries():
    lookup = {(tuple(t), s): k for k, (kind, t, s) in tasks().items() if kind == "pair"}
    with ExitStack() as stack:
        arcs = [stack.enter_context(ZipFile(m.ROOT / "images.zip")) for m in MODELS]
        native(arcs, lookup)
        for model, arc, title in zip(MODELS[1:], arcs[1:], TITLES[1:], strict=True):
            root = model.ROOT
            for i in range(4):
                pairs = SET["pairs"][50 * i : 50 * i + 50]
                items = [
                    (lookup[(a, r, b), s], f"{a} {r} {b} / {s}") for a, r, b, s in pairs
                ]
                sheet(
                    arc,
                    items,
                    9,
                    6,
                    225,
                    f"{title}    /    Reversals {i * 25 + 1} to {i * 25 + 25} of 100",
                ).save(root / f"pairs-{i}.png")
            doc = {"fields": LABELS, "groups": collect(root, MODELS[0].ROOT)}
            for single in ("base", "novel"):
                assert doc["groups"][single]["old"] == doc["groups"][single]["new"]
            (root / "report.json").write_text(json.dumps(doc, indent=1) + "\n")
            print(root, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    diagnostics()
    galleries()
