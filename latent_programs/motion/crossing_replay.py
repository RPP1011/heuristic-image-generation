"""Audit compressed scenes, compare renders and show selected local interventions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import strip
from . import view3d as v
from .anchor_replay import GRAY, GREEN, INK, ORANGE, PAPER, heat, paste, text
from .crossing_confirm import DEST
from .crossing_eval import CACHE, OUT, digest
from .crossing_program import load
from .drift_eval import RESULT
from .shield_eval import CACHE as OBSERVED


def chart(test, drift):
    im = Image.new("RGB", (1210, 710), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 32, 27, "Motion improved RGB rendering across 16 new scenes", 32, True)
    text(
        d,
        32,
        83,
        "Each row is one scene. Positive values favor motion. Black ticks mark zero change.",
        19,
        color=GRAY,
    )
    labels = ["RGB error reduction", "3D error reduction", "Tint share gain (pp)"]
    for i, label in enumerate(labels):
        text(d, 167 + 342 * i, 146, label, 20, True)
    for h, (a, b) in enumerate(zip(test, drift, strict=True)):
        assert a["id"] == b["id"]
        y = 198 + 26 * h
        text(d, 33, y, "Scene " + str(a["id"]), 15, color=GRAY, align="lm")
        metrics = [z["metrics"] for z in a["views"]]
        delta = [
            np.mean([m[t]["mae"] - m[u]["mae"] for m in metrics])
            for t, u in (("rgb_time", "rgb_motion"), ("time", "motion"))
        ]
        delta.append(
            100
            * np.mean(
                [
                    z["scores"]["group"]["tint"] - z["scores"]["nearest"]["tint"]
                    for z in b["views"]
                ]
            )
        )
        for i, x in enumerate(delta):
            scale = 27 if i < 2 else 7
            zero = 167 + 342 * i + 115
            end = zero + x * scale
            color = GREEN if x > 0 else ORANGE
            d.line((zero - 110, y, zero + 110, y), fill="#d5dede", width=1)
            d.line((zero, y, end, y), fill=color, width=9)
            d.line((zero, y - 9, zero, y + 9), fill=INK, width=2)
            text(d, zero + 176, y, f"{x:+.2f}", 15, True, color, "rm")
    text(
        d,
        33,
        637,
        "Image error compares the same points with and without motion. Both renders use the same time weights.",
        18,
        color=GRAY,
    )
    text(
        d,
        33,
        670,
        "Tint compares local groups with 64 nearest points at the same seed. Background seeds receive zero credit.",
        18,
        color=GRAY,
    )
    im.save(Path(__file__).with_name("crossing.png"))


def export(records):
    samples = []
    for rec in records:
        key = rec["key"]
        with np.load(CACHE / (key + "_rgb.npz")) as f:
            scene = strip.pack(f["cloud"], f["code"])
        model = strip.read(scene)
        if (
            digest(model.cloud) != rec["hash"]
            or digest(model.code) != rec["motion_hash"]
        ):
            raise ValueError("model did not survive byte round trip")
        (CACHE / (key + ".hlm")).write_bytes(scene)
        samples.append(
            {
                "key": key,
                "bytes": len(scene),
                "digest": digest(np.frombuffer(scene, np.uint8)),
            }
        )
    print(
        len(samples),
        "scenes",
        min(a["bytes"] for a in samples),
        max(a["bytes"] for a in samples),
    )
    OUT.with_name("motion_strip.json").write_text(json.dumps(samples, indent=1) + "\n")


def gallery(test, drift):
    im = Image.new("RGB", (1300, 1090), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 24, 21, "When does the tint follow the moving object?", 31, True)
    text(
        d,
        24,
        73,
        "Four selected examples from 64 held-out images. Orange marks the change made by tinting 64 points.",
        18,
        color=GRAY,
    )
    for i, name in enumerate(
        (
            "Reference",
            "Time only",
            "RGB motion",
            "3D motion",
            "Tinted RGB",
            "Tint effect",
        )
    ):
        text(d, 25 + 210 * i, 118, name, 18, True)
    examples = [("9_08", 5), ("9_01", 11), ("9_13", 11), ("9_08", 17)]
    for h, (key, t) in enumerate(examples):
        a = next(z for z in test if z["key"] == key)
        rec = next(z for z in drift if z["key"] == key)
        v1 = next(z for z in a["views"] if z["time"] == t)
        v2 = next(z for z in rec["views"] if z["time"] == t)
        j = v1["view"]
        with np.load(OBSERVED / (key + ".npz")) as f:
            ref = f["rgb"][j]
        model = strip.read((CACHE / (key + ".hlm")).read_bytes())
        rgb, edit, trace = strip.inspect(model, v2["index"], t, 1.0, (20, -18, 6))
        assert (
            digest(np.asarray(trace["ids"], "<i4")) == v2["scores"]["group"]["id_hash"]
        )
        time, _ = model.draw(model.src[0], t, trace["ids"], mode="time")
        prog, cameras = load(a)
        synthetic, _ = prog.draw(cameras[j], t, [0])
        for m, tile in (("motion", synthetic), ("rgb_motion", rgb), ("rgb_time", time)):
            np.testing.assert_allclose(
                v.metrics(ref, tile)["mae"], v1["metrics"][m]["mae"], atol=1e-6
            )
        y = 152 + 234 * h
        for i, tile in enumerate([ref, time, rgb, synthetic, edit, heat(rgb, edit)]):
            paste(im, (25 + 210 * i, y), tile, size=198)
        s = v2["scores"]
        gain = s["group"]["tint"] - s["nearest"]["tint"]
        text(
            d,
            25,
            y + 205,
            f"{key}    /    frame {t}    /    seed {trace['group']['seed']}",
            16,
            color=GRAY,
        )
        text(
            d,
            452,
            y + 205,
            f"RGB error   {v1['metrics']['rgb_time']['mae']:.2f} → {v1['metrics']['rgb_motion']['mae']:.2f}",
            16,
            True,
        )
        text(
            d,
            865,
            y + 205,
            f"On object   {s['nearest']['tint']:.1%} nearest  →  {s['group']['tint']:.1%} group",
            16,
            True,
            GREEN if gain > 0 else ORANGE,
        )
    im.save(CACHE / "gallery.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", action="store_true")
    p.add_argument("--gallery", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    test = json.loads(DEST.read_text())["scenes"]
    records = json.loads(RESULT.read_text())["scenes"]
    drift = [x for x in records if x["key"].startswith("9_")]
    if args.chart:
        chart(test, drift)
    if args.gallery:
        export(records)
        gallery(test, drift)
