"""Check the effects of the axis edit on every reversal. Publish all severe cases."""

import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from discovery.geometry import decode
from discovery.hidden import interval
from discovery.review import SET, tasks
from framing.report import FIELDS, measure
from framing.scale import mask
from quality.report import LABELS, collect, sheet

from . import generate
from .contact import ROOT, separate
from .place import axis_sign
from .render import frame, sha

EXTRA = ["severe", "over_limit", "near", "moved", "displacement"]


def geometry(z, relation, step):
    v = measure(z, relation)
    a, b = map(mask, z["groups"][1:])
    near = np.any(cv2.dilate(a, np.ones((7, 7), "uint8")) & b)
    return v + [int(v[11] > 0.25), int(v[11] > 0.04), int(near), int(step > 0), step]


def check(item):
    cv2.setNumThreads(1)
    key, (a, phrase, b, seed), old = item
    relation = phrase.split()[0]
    z = generate.plan(f"{a} {phrase} {b}", seed)
    assert frame(z) == old["frames"]
    before = geometry(z, phrase, 0)
    assert before[: len(FIELDS)] == old["values"]
    step = separate(z["groups"][1:], relation)
    after = geometry(z, phrase, step)
    assert after[0] == 1 and after[4] == 0
    assert after[2] - before[2] == step or abs(after[2] - before[2] - step) < 1e-6
    axis = axis_sign(relation)[0]
    assert all(
        u[1 - axis] == v[1 - axis] for u, v in zip(frame(z), old["frames"], strict=True)
    )
    buf = io.BytesIO()
    Image.fromarray(decode(z)).save(buf, format="PNG")
    frames = frame(z)
    for g in z["groups"][1:]:
        del g["x"], g["y"]
    assert sha(json.dumps(z, separators=(",", ":")).encode()) == old["except_xy"]
    return key, seed, sha(buf.getvalue()), {"frames": frames, "values": [before, after]}


def report():
    suite = tasks()
    original = json.loads((generate.ROOT / "manifest.json").read_text())
    current = json.loads((ROOT / "manifest.json").read_text())
    rows = json.loads((generate.ROOT / "rows.json").read_text())
    index = {(tuple(t), s): k for k, (_, t, s) in suite.items()}
    pairs = [(index[(a, r, b), s], (a, r, b, s)) for a, r, b, s in SET["pairs"]]
    inputs = [(key, p, rows[key]["joint"]) for key, p in pairs]
    assert len(pairs) == 200
    for k, (kind, _, _) in suite.items():
        if kind != "pair":
            assert original[k] == current[k]
    by_seed = defaultdict(list)
    result = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, s, digest, record in pool.map(check, inputs, chunksize=3):
            assert current[k]["sha256"] == digest
            result[k] = record
            by_seed[s].append(record["values"])
    x = np.array(list(by_seed.values()), float)
    assert x.shape == (100, 2, 2, len(FIELDS + EXTRA))
    units = x.mean(1)
    summary = {
        "fields": FIELDS + EXTRA,
        "methods": ["joint", "contact"],
        "means": interval(units),
        "joint_minus_contact": interval(units[:, 0] - units[:, 1]),
        "max_overlap": x[:, :, :, 11].max((0, 1)).tolist(),
        "max_movement": int(x[:, :, :, -1].max()),
        "counts": {
            name: x[:, :, :, i].sum((0, 1)).astype(int).tolist()
            for i, name in enumerate(FIELDS + EXTRA)
            if name in ["correct", "outside", "severe", "over_limit", "near", "moved"]
        },
    }
    print(
        summary["counts"],
        np.round(summary["joint_minus_contact"][11:], 5),
        summary["max_overlap"],
        summary["max_movement"],
        flush=True,
    )
    (ROOT / "rows.json").write_text(json.dumps(result, indent=1) + "\n")
    (ROOT / "geometry.json").write_text(json.dumps(summary, indent=1) + "\n")
    labels = [(key, f"{a} {r} {b} / {s}") for key, (a, r, b, s) in pairs]
    with (
        ZipFile(ROOT / "images.zip") as arc,
        ZipFile(generate.ROOT / "images.zip") as prior,
    ):
        severe = [
            (k, f"{name}     {100 * before[11]:.1f}% to {100 * after[11]:.1f}%")
            for k, name in labels
            for before, after in [result[k]["values"]]
            if before[11] > 0.25
        ]
        assert len(severe) == 38
        sheet(
            arc,
            severe,
            10,
            4,
            201,
            "All 38 initial overlaps above 25%    /    Joint layout and position edit",
            old=prior,
        ).save(ROOT / "severe.png")
        for i in range(4):
            sheet(
                arc,
                labels[i * 50 : i * 50 + 50],
                9,
                6,
                225,
                f"Visibility edit    /    Reversals {25 * i + 1} to {25 * i + 25} of 100",
            ).save(ROOT / f"pairs-{i}.png")
    doc = {"fields": LABELS, "groups": collect(ROOT, generate.ROOT)}
    (ROOT / "report.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    report()
