"""Replay discrete commands and compare the foreground hypotheses in images."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import shield
from . import view3d as v
from .anchor_replay import GRAY, GREEN, ORANGE, PAPER, heat, paste, text
from .program import Scene
from .return_eval import TINT, measure
from .shield_eval import CACHE, OUT


def load(record):
    with np.load(CACHE / (record["key"] + ".npz")) as data:
        cloud, o, r = data["cloud"], data["o"], float(data["r"])
        fields = {k: data[k] for k in v.Camera.__annotations__}
        cams = [
            v.Camera(
                **{k: float(a[i]) if k == "k1" else a[i] for k, a in fields.items()}
            )
            for i in range(12)
        ]
    if hashlib.sha256(cloud.tobytes()).hexdigest() != record["hash"]:
        raise ValueError("different scene codes")
    return Scene(cloud), o, r, cams


def title(rec):
    return (
        rec["detail"]
        .get("category", f"MOVi-E {rec['id']}")
        .replace("_", " ")
        .title()
        .replace("Movi-E", "MOVi-E")
    )


def example(rec, j, cmd, tint, gate="combined"):
    scene, o, r, cams = load(rec)
    src = [cams[k] for k in v.SOURCE]
    out = []
    for method in ("base", "partial"):
        base, (edit,), trace = shield.draw(
            scene, o, r, src, cams[j], [cmd], tint, gate=gate, method=method
        )
        out.append((base, edit, trace))
    assert out[0][-1]["decisions"][0]["ids"] == out[1][-1]["decisions"][0]["ids"]
    return out


def gallery(scenes):
    picks = []
    for domain in ("photo", "movi"):
        cases = []
        for rec in scenes:
            if rec["domain"] != domain:
                continue
            for panel in rec["views"]:
                j = panel["view"]
                m = panel["metrics"]
                rows = [
                    a
                    for a in rec["rows"]
                    if a["view"] == j
                    and a["visible"]
                    and a["scores"]["combined"] >= 0.04
                ]
                if not rows:
                    continue
                row = max(
                    rows, key=lambda a: min(a["partial"]["local"], a["base"]["local"])
                )
                cases.append((m["partial"]["mae"] - m["base"]["mae"], rec, row, m))
        cases.sort(key=lambda a: a[0])
        picks.extend([cases[0], cases[-1]])
    im = Image.new("RGB", (1312, 1020), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 25, 20, "What changes when each point gets a visibility weight?", 31, True)
    text(
        d,
        25,
        71,
        "Largest improvement and regression by image error in each set, among views with a visible, enabled edit.",
        18,
        color=GRAY,
    )
    for col, s in enumerate(
        (
            "Reference",
            "Previous",
            "Per point",
            "Image change",
            "Previous tint",
            "Per-point tint",
            "Tint change",
        )
    ):
        text(d, 25 + 182 * col, 119, s, 17, True)
    for i, (diff, rec, row, scores) in enumerate(picks):
        j = row["view"]
        cmd = rec["commands"][row["query"]]
        with np.load(CACHE / (rec["key"] + ".npz")) as data:
            ref = data["rgb"][j]
        (base, edit, _), (new, tinted, _) = example(rec, j, cmd, TINT)
        for name, a, b in (("base", base, edit), ("partial", new, tinted)):
            assert abs(v.metrics(ref, a)["mae"] - scores[name]["mae"]) < 1e-5
            assert measure(a, b, row["target"])["local"] == row[name]["local"]
        y = 150 + 207 * i
        for col, a in enumerate(
            (ref, base, new, heat(base, new), edit, tinted, heat(new, tinted))
        ):
            paste(im, (25 + 182 * col, y), a, row["target"] if col == 6 else None, 172)
        text(
            d,
            25,
            y + 179,
            f"{title(rec)}    /    {rec['key']}    /    view {j:02d}",
            16,
            True,
        )
        text(
            d,
            575,
            y + 179,
            f"MAE   {scores['base']['mae']:.2f}  →  {scores['partial']['mae']:.2f}     ({diff:+.2f})",
            16,
            True,
            GREEN if diff < 0 else ORANGE,
        )
        text(
            d,
            957,
            y + 179,
            f"Edit {row['query']:02d}    /    {cmd['path'][1:7] + cmd['direction']}",
            16,
            color=GRAY,
        )
    text(
        d,
        25,
        986,
        "Orange shows absolute RGB change. The ring marks the projected reference point. All camera views were withheld.",
        16,
        color=GRAY,
    )
    im.save(CACHE / "gallery.png")


def replay(rec, query, code, gate, tint, stem):
    if code is None:
        c = rec["commands"][query]
        code = c["path"][1:7] + c["direction"]
    if len(code) != 10 or len(bytes.fromhex(code)) != 5:
        raise ValueError("expected ten hex digits")
    command = {"path": "!" + code[:6] + "/64", "direction": code[6:]}
    im = Image.new("RGB", (1094, 901), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 24, 20, f"{title(rec)}    /    {code}    /    {gate}", 27, True)
    text(
        d,
        24,
        67,
        "Rows show per-point rendering, the edited view and its tint footprint.",
        18,
        color=GRAY,
    )
    traces = []
    for i, j in enumerate(v.TARGET):
        _, (a, b, trace) = example(rec, j, command, tint, gate)
        t = trace["decisions"][0]
        x = 23 + i * 265
        text(
            d,
            x,
            112,
            f"View {j:02d}    {t['scores'][gate]:+.2f}    "
            + ("on" if t["show"] else "off"),
            18,
            True,
        )
        for k, array in enumerate((a, b, heat(a, b))):
            paste(im, (x, 145 + 244 * k), array, size=233)
        traces.append({"view": j, **trace})
    stem.parent.mkdir(parents=True, exist_ok=True)
    im.save(stem.with_suffix(".png"))
    stem.with_suffix(".json").write_text(
        json.dumps(
            {"hash": rec["hash"], "code": code, "tint": tint, "views": traces},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def chart(data):
    im = Image.new("RGB", (1160, 746), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 30, 23, "Can depth votes improve visibility?", 32, True)
    text(
        d,
        30,
        78,
        "Change from the previous renderer     /     95% paired intervals by scene",
        18,
        color=GRAY,
    )
    tests = [
        ("RGB error", "Per-point weighting", "image", "partial-base", "mae", -1, 1.2),
        (
            "Image structure",
            "Per-point weighting",
            "image",
            "partial-base",
            "ssim",
            1,
            0.02,
        ),
        (
            "Hidden rejection",
            "Camera veto at 93% recall",
            "edit",
            "veto-combined",
            "reject93",
            100,
            14,
        ),
        ("Balanced edits", "Camera veto", "edit", "veto-combined", "balanced", 100, 10),
        (
            "Balanced edits",
            "Per-point weighting",
            "edit",
            "partial-combined",
            "balanced",
            100,
            10,
        ),
        (
            "Balanced edits",
            "Radius adjustment",
            "edit",
            "radius-combined",
            "balanced",
            100,
            10,
        ),
    ]
    for i, (name, sub, task, method, metric, factor, _) in enumerate(tests):
        y = 201 + i * 79
        text(d, 30, y - 19, name, 19, True)
        text(d, 30, y + 8, sub, 15, color=GRAY)
        vals = [
            data["summary"][k][task]["differences"][method][metric]
            for k in ("photo", "movi")
        ]
        scale = (
            105 / max(max(abs(x) for x in a["ci"]) for a in vals)
            if any(x != 0 for a in vals for x in a["ci"])
            else 1
        )
        for j, a in enumerate(vals):
            x = 395 + 433 * j
            if not i:
                text(
                    d,
                    x - 106,
                    124,
                    ["uCO3D    /    24 subjects", "MOVi-E    /    31 scenes"][j],
                    21,
                    True,
                )
            color = GREEN if a["mean"] * factor > 0 else ORANGE
            left, right = sorted(x + np.sign(factor) * z * scale for z in a["ci"])
            center = x + np.sign(factor) * a["mean"] * scale
            d.line((x - 110, y, x + 110, y), fill="#d0dcd9", width=1)
            d.line((x, y - 25, x, y + 25), fill=GRAY, width=1)
            d.line((left, y, right, y), fill=color, width=4)
            d.ellipse((center - 6, y - 6, center + 6, y + 6), fill=color)
            val = (
                f"{factor * a['mean']:+.2f} pp"
                if factor == 100
                else f"{factor * a['mean']:+.4f}"
            )
            text(d, x + 126, y - 17, val, 17, True, color)
            text(d, x + 126, y + 6, f"{a['n']} scenes", 14, color=GRAY)
        d.line((30, y + 39, 1125, y + 39), fill="#dde4e0")
    text(
        d,
        30,
        674,
        "Left is worse. Right is better. Each row has its own scale. RGB error is shown as a reduction.",
        17,
        color=GRAY,
    )
    text(
        d,
        30,
        706,
        "Image structure uses SSIM. The lower four rows show percentage points. Radius is exploratory.",
        16,
        color=GRAY,
    )
    im.save(Path(__file__).with_name("shield.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", action="store_true")
    p.add_argument("--gallery", action="store_true")
    p.add_argument("--scene")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--query", type=int, default=0)
    group.add_argument("--code")
    p.add_argument("--tint", type=int, nargs=3, default=TINT)
    p.add_argument("--gate", choices=shield.CUTS, default="combined")
    p.add_argument("--out", type=Path, default=CACHE / "replay")
    args = p.parse_args()
    cv2.setNumThreads(1)
    data = json.loads(OUT.read_text())
    if args.chart:
        chart(data)
    if args.gallery:
        gallery(data["scenes"])
    if args.scene:
        lookup = {a["key"]: a for a in data["scenes"]}
        if args.scene not in lookup:
            p.error("unknown scene")
        replay(
            lookup[args.scene], args.query, args.code, args.gate, args.tint, args.out
        )
    elif not (args.chart or args.gallery):
        p.error("choose --scene, --chart or --gallery")
