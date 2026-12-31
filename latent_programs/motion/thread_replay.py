"""Render four queries from a packed RGB scene and a 16-byte trajectory."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import source, strip, thread, thread_eval, thread_gate
from .anchor_replay import GRAY, GREEN, ORANGE, PAPER, heat, paste, text

OUT = thread_eval.CACHE / "replay"


def replay(scene, code, out, matched=False):
    """No input observations, query references or scoring records are required."""
    raw = scene.read_bytes()
    model = strip.read(raw)
    ids = thread.bind(model, code)
    cues = thread_gate.evidence(model, ids)
    trace = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "code": code,
        "path": thread.decode(code).tolist(),
        "ids": ids.tolist(),
        "matched_gate": matched,
        "tint": list(thread_eval.TINT),
        "scores": {k: v.tolist() for k, v in cues.items()},
        "queries": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (1040, 874), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 22, 21, "One edit across four withheld frames", 30, True)
    mode = "Matched gate" if matched else "Always visible"
    text(
        d,
        22,
        70,
        f"{code}     /     {len(ids)} fixed point IDs     /     {mode}",
        18,
        color=GREEN,
    )
    for j, t in enumerate(thread_eval.TIMES):
        base, (raw_edit,) = thread_eval.render(model, t, [ids])
        allow, risk = thread_gate.decide(cues["matched"], t)
        show = allow or not matched
        edit = raw_edit if show else base
        peak = int(np.abs(edit.astype(int) - base).sum(2).max())
        trace["queries"].append({"t": t, "risk": risk, "show": show, "peak": peak})
        x = 22 + 252 * j
        text(d, x, 113, f"Frame {t}    /    {'shown' if show else 'hidden'}", 18, True)
        for i, (name, a) in enumerate(
            [("base", base), ("edit", edit), ("heat", heat(base, edit))]
        ):
            paste(im, (x, 149 + 219 * i), a, size=212)
            Image.fromarray(a).save(out / f"{t:02d}_{name}.png")
        text(d, x, 811, f"Mismatch {risk:.1f} / 35", 16, color=GRAY)
    text(
        d,
        22,
        846,
        "Rows show the original render, edit and absolute RGB change. The optional gate hides edits above 35.",
        16,
        color=GRAY,
    )
    im.save(out / "frames.png")
    (out / "trace.json").write_text(json.dumps(trace, indent=1, allow_nan=False) + "\n")
    print(scene, code, out / "frames.png")
    return trace


def gallery(out):
    """Selected post-scoring examples. Read ground truth only for this audit."""
    data = json.loads(thread_eval.file("fresh").read_text())
    records = {s["key"]: s for s in data["scenes"]}
    examples = [
        ("10_15", 3, 11, "Dynamic gain"),
        ("10_08", 6, 17, "Dynamic miss"),
        ("10_10", 4, 11, "Blocked"),
        ("10_10", 4, 17, "Visible again"),
    ]
    with (source.ROOT / source.name("test", 10)).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != data["shards"]["10"]:
            raise ValueError("unexpected cached MOVi-E shard")
    needed = {key for key, *_ in examples}
    clips = {
        f"10_{i:02d}": scene
        for i, scene in enumerate(source.scenes("test", 10))
        if f"10_{i:02d}" in needed
    }
    out.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (1300, 1150), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 24, 22, "Can one edit follow a moving surface?", 31, True)
    text(
        d,
        24,
        75,
        "Selected cases. Rings mark the original click and the projected surface, even behind another object.",
        18,
        color=GRAY,
    )
    for i, title in enumerate(
        [
            "Click at frame 3",
            "Reference",
            "Direct change",
            "Consensus",
            "Gated edit",
            "Gated change",
        ]
    ):
        text(d, 24 + 210 * i, 120, title, 18, True)
    for h, (key, k, t, title) in enumerate(examples):
        s, rec = clips[key], records[key]
        cmd = rec["commands"][k]
        view = next(a for a in rec["views"] if a["t"] == t)
        row = view["rows"][k]
        raw = (thread_eval.CACHE / (key + ".hlm")).read_bytes()
        assert rec["id"] == s["id"] and hashlib.sha256(raw).hexdigest() == rec["sha256"]
        model = strip.read(raw)
        names = ("direct", "consensus")
        ids = [thread.bind(model, cmd["codes"][m]) for m in names]
        base, edits = thread_eval.render(model, t, ids)
        np.testing.assert_allclose(
            thread_eval.v.metrics(s["rgb"][t], base)["mae"], view["mae"], atol=1e-6
        )
        for m, edit in zip(names, edits, strict=True):
            observed = thread_eval.evaluate(
                base, edit, np.asarray(row["xy"]), s["seg"][t] == row["label"]
            )
            np.testing.assert_allclose(observed, row["scores"][m], atol=0.0002)
        assert row["blocked"] if h == 2 else row["seen"]
        show, risk = thread_gate.decide(
            thread_gate.evidence(model, ids[1])["matched"], t
        )
        gated = edits[1] if show else base
        y = 156 + 244 * h
        tiles = [
            s["rgb"][3],
            s["rgb"][t],
            heat(base, edits[0]),
            heat(base, edits[1]),
            gated,
            heat(base, gated),
        ]
        for i, tile in enumerate(tiles):
            paste(
                im,
                (24 + 210 * i, y),
                tile,
                cmd["click"] if i == 0 else row["xy"],
                size=198,
            )
        label = f"{title}    /    {key}   frame {t}"
        text(d, 24, y + 208, label, 17, True)
        a, b = [row["scores"][m][0] for m in names]
        comparison = (
            f"Local share   {a:.1%}   →   {b:.1%}"
            if row["seen"]
            else "Edit leaked onto blocker"
        )
        text(
            d,
            444,
            y + 208,
            comparison,
            17,
            True,
            GREEN if b > a and row["seen"] else ORANGE,
        )
        text(
            d,
            864,
            y + 208,
            f"Gate {'open' if show else 'closed'}    /    mismatch {risk:.1f}",
            17,
            color=GRAY,
        )
        print(key, k, t, cmd["codes"]["consensus"], comparison, show)
    text(
        d,
        24,
        1120,
        "Orange shows absolute RGB change. Local share measures change on the original instance within six pixels of the target.",
        16,
        color=GRAY,
    )
    im.save(out / "gallery.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", nargs="?", type=Path)
    p.add_argument("code", nargs="?", help="trajectory as 32 hexadecimal digits")
    p.add_argument(
        "--matched",
        action="store_true",
        help="suppress when matched mismatch exceeds 35",
    )
    p.add_argument(
        "--gallery",
        action="store_true",
        help="audit selected outcomes with cached evaluation references",
    )
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.gallery:
        if args.scene or args.code or args.matched:
            p.error("--gallery uses its own recorded codes and gate")
        gallery(args.out)
    elif args.scene and args.code:
        replay(args.scene, args.code, args.out, args.matched)
    else:
        p.error("provide scene and code, or --gallery")
