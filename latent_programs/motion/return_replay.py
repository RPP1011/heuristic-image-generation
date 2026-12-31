"""Render a position + direction code, or regenerate the report figures."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import locked, resolve
from . import sightline as sl
from . import view3d as v
from .anchor_replay import GRAY, GREEN, INK, ORANGE, PAPER, heat, load, paste, text
from .return_eval import CACHE, OUT, TINT, measure


def name(rec):
    return rec["class"].split("_computer")[0].replace("_", " ").capitalize()


def chart(data):
    im = Image.new("RGB", (1110, 698), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 30, 22, "Does an edit disappear and come back?", 33, True)
    text(
        d,
        30,
        75,
        "Eight new uCO3D subjects     /     288 source clicks     /     1,100 in-frame projections",
        19,
        color=GRAY,
    )
    text(d, 30, 123, "Previous renderer", 17, True, GRAY)
    text(d, 239, 123, "With visibility rule", 17, True, GREEN)
    text(d, 467, 123, "Each bar runs from 0 to 100%. Higher is better.", 17, color=GRAY)
    cols = [
        ("hit", "Visible and hit"),
        ("quiet", "Hidden and quiet"),
        ("return", "Both in sequence"),
    ]
    for k, (_, header) in enumerate(cols):
        text(d, 216 + k * 294, 171, header, 19, True)
    for i, rec in enumerate(data["scenes"] + [None]):
        y = 218 + 46 * i
        row = rec["metrics"] if rec else data["summary"]["means"]
        if not rec:
            d.line((30, y - 8, 1079, y - 8), fill=INK, width=2)
        text(d, 30, y + 6, name(rec) if rec else "Mean", 16, True)
        for k, (key, _) in enumerate(cols):
            x = 216 + k * 294
            for w, (method, color) in enumerate(
                (("always", GRAY), ("combined", GREEN))
            ):
                frac = row[method][key]
                yy = y + w * 14
                d.rectangle((x, yy, x + 139, yy + 9), fill="#dfe6e4")
                if frac:
                    d.rectangle((x, yy, x + round(139 * frac), yy + 9), fill=color)
                text(
                    d, x + 148 + w * 63, y + 6, f"{100 * frac:.1f}%", 15, bool(w), color
                )
    text(
        d,
        30,
        650,
        "Return requires silence when hidden and an edit within 8 pixels in the next tested view.",
        17,
        color=GRAY,
    )
    im.save(Path(__file__).with_name("return.png"))


def generate(i, rec, code, tint, views):
    if len(code) != 10 or len(bytes.fromhex(code)) != 5:
        raise ValueError("expected ten hex digits")
    cmd = {"path": "!" + code[:6] + "/64", "direction": code[6:]}
    scene, o, r, cams = load(i, rec, split="return", cache=CACHE)
    src = [cams[j] for j in v.SOURCE]
    ids = scene.select(cmd["path"])
    out = []
    for j in views:
        base, (edit,), (trace,) = sl.draw(scene, o, r, src, cams[j], [cmd], tint)
        ref, (always,) = locked.draw(scene.base, o, r, src, cams[j], [ids], tint)
        np.testing.assert_array_equal(base, ref)
        np.testing.assert_array_equal(edit, always if trace["show"] else base)
        assert trace["ids"] == ids.tolist()
        out.append((base, always, edit, dict(view=j, **trace)))
    return out


def gallery(records):
    # Illustrative cases selected after scoring. Include both kinds of error.
    cases = [
        (5, 0, "Returns"),
        (0, 29, "Returns"),
        (6, 31, "Leaks"),
        (2, 23, "Stays off"),
    ]
    im = Image.new("RGB", (1290, 1002), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 24, 20, "One click, two later views", 32, True)
    text(
        d,
        24,
        68,
        "Left group    /    hidden in the reference cloud                       Right group    /    visible again",
        18,
        color=GRAY,
    )
    for x, title in zip(
        [24, 199, 374, 549, 740, 915, 1090],
        [
            "Source click",
            "Always on",
            "With rule",
            "Change",
            "Always on",
            "With rule",
            "Change",
        ],
    ):
        text(d, x, 110, title, 17, True)
    for row, (i, k, label) in enumerate(cases):
        rec = records[i]
        t = rec["records"][k]
        code = t["path"][1:7] + t["direction"]
        a, b = next(
            (rec["rows"][u], rec["rows"][w])
            for u, w in rec["episodes"]
            if rec["rows"][u]["query"] == k
        )
        scene, o, r, cams = load(i, rec, split="return", cache=CACHE)
        src = [cams[j] for j in v.SOURCE]
        orig = resolve.render(scene.base, o, r, src, src[0])[0]
        y = 143 + 208 * row
        paste(im, (24, y), orig, t["click"])
        text(d, 24, y + 175, name(rec), 16, True)
        text(d, 199, y + 175, code, 16, color=GRAY)
        for x, ref, (base, always, edit, trace) in zip(
            (374, 915),
            (a, b),
            generate(i, rec, code, TINT, [a["view"], b["view"]]),
            strict=True,
        ):
            meas = measure(base, always, ref["target"])
            assert meas["peak"] == ref["peak"] and meas["local"] == ref["local"]
            assert abs(trace["score"] - ref["scores"]["combined"]) < 1e-7
            paste(im, (x - 175, y), always)
            paste(im, (x, y), edit)
            paste(im, (x + 175, y), heat(base, edit), ref["target"])
            state = "on" if trace["show"] else "off"
            text(
                d,
                x,
                y + 175,
                f"View {trace['view']:02d}    {trace['score']:+.2f}    {state}",
                16,
                True,
            )
        text(d, 1130, y + 175, label, 16, True, GREEN if label == "Returns" else ORANGE)
    text(
        d,
        24,
        972,
        "Rings show the click and its reference projections. Orange shows change from the unedited render. The tint turns on at +0.04.",
        16,
        color=GRAY,
    )
    im.save(CACHE / "gallery.png")


def replay(i, rec, code, tint, stem):
    im = Image.new("RGB", (1040, 862), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 22, 17, f"{name(rec)}    /    {code}    /    64 fixed samples", 26, True)
    text(
        d,
        22,
        62,
        "Top to bottom    /    always on, visibility rule, change from base",
        18,
        color=GRAY,
    )
    traces = []
    for col, (base, always, edit, trace) in enumerate(
        generate(i, rec, code, tint, v.TARGET)
    ):
        x = 22 + 252 * col
        state = "on" if trace["show"] else "off"
        text(
            d,
            x,
            106,
            f"View {trace['view']:02d}    {trace['score']:+.2f}    {state}",
            17,
            True,
        )
        for k, a in enumerate((always, edit, heat(base, edit))):
            paste(im, (x, 137 + 224 * k), a, size=216)
        traces.append(trace)
    text(
        d,
        22,
        819,
        f"RGB5 increments {tuple(tint)}     /     The tint turns on at +0.04.",
        16,
        color=GRAY,
    )
    stem.parent.mkdir(exist_ok=True, parents=True)
    im.save(stem.with_suffix(".png"))
    stem.with_suffix(".json").write_text(
        json.dumps(
            {
                "code": code,
                "tint": tint,
                "id": rec["id"],
                "cloud_sha256": rec["cloud_sha256"],
                "views": traces,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", action="store_true")
    p.add_argument("--gallery", action="store_true")
    p.add_argument("--scene", type=int, choices=range(8))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--query", type=int, choices=range(36), default=0)
    group.add_argument("--code")
    p.add_argument("--tint", type=int, nargs=3, default=TINT)
    p.add_argument("--out", type=Path, default=CACHE / "replay")
    args = p.parse_args()
    data = json.loads(OUT.read_text())
    if args.chart:
        chart(data)
    if args.gallery:
        gallery(data["scenes"])
    if args.scene is not None:
        rec = data["scenes"][args.scene]
        t = rec["records"][args.query]
        replay(
            args.scene,
            rec,
            args.code or t["path"][1:7] + t["direction"],
            args.tint,
            args.out,
        )
    elif not (args.chart or args.gallery):
        p.error("choose --scene, --chart or --gallery")
