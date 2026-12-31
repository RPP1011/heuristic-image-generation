"""Resolve one click from a short video, or render an existing address offline."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import anchor, arc_data, arc_track, locked, resolve
from . import view3d as v
from .anchor_eval import TINT
from .anchor_replay import (
    GRAY,
    GREEN,
    INK,
    ORANGE,
    PAPER,
    heat,
    load,
    paste,
    replay,
    text,
)
from .orbit_eval import CACHE, OUT
from .transfer import footprint


def track(scene, o, r, cams, index, click):
    front, prior = anchor.vote(scene.base, o, r, cams[0], click)
    with np.load(v.ROOT / "orbit.npz") as f:
        _, frames, arc, ids = arc_data.read(f, index)
    fits = arc_track.estimates(frames, arc, o, r, [click], [front])[0]
    path, trace = fits["pooled"]
    return path, {
        "click": list(click),
        "frames": ids.tolist(),
        "base": front,
        "depth": prior,
        "tracks": trace,
    }


def gallery(records):
    # Selected before plotting. Show gains, a regression, and a failed transfer.
    cases = [(3, 5, 8), (10, 2, 8), (7, 3, 5), (8, 0, 2), (1, 0, 2), (9, 0, 8)]
    im = Image.new("RGB", (1325, 1388), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 28, 24, "One click, two ways to find its depth", 34, True)
    text(
        d,
        28,
        82,
        "Both methods tint 64 codes. Rings show the click and target radius. Orange marks absolute RGB change.",
        20,
    )
    for j, label in enumerate(
        ["Click", "New view", "Stereo tint", "Change", "Tracked tint", "Change"]
    ):
        text(d, 209 + 183 * j, 138, label, 17, True, GREEN)
    for n, (i, k, j) in enumerate(cases):
        rec = records[i]
        scene, o, r, cams = load(i, rec, split="orbit", cache=CACHE)
        src = [cams[t] for t in v.SOURCE]
        trace = rec["traces"][k]
        row = next(rr for rr in rec["rows"] if rr["query"] == k and rr["view"] == j)
        predicted, _ = track(scene, o, r, cams, i, np.array(trace["click"], dtype="f"))
        assert predicted == trace["paths"]["pooled"]
        methods = ["front", "pooled"]
        selections = [scene.select(trace["paths"][method]) for method in methods]
        base, edits = locked.draw(scene.base, o, r, src, cams[j], selections, TINT)
        y = 176 + 194 * n
        text(d, 26, y + 12, rec["class"].replace("_", " ").capitalize(), 19, True)
        text(d, 26, y + 47, f"View {j:02d}  /  click {k}", 16, False, GRAY)
        text(d, 26, y + 83, predicted, 16, True, GREEN)
        paste(
            im,
            (209, y),
            resolve.render(scene.base, o, r, src, src[0])[0],
            trace["click"],
            176,
        )
        paste(im, (392, y), base, size=176)
        labels = []
        for t, edit in enumerate(edits):
            measurement = footprint(base, edit, np.asarray(row["target"]))
            for metric in ("error", "fraction"):
                np.testing.assert_allclose(
                    measurement[metric], row["scores"][methods[t]][metric]
                )
            labels.append(
                "miss" if measurement["xy"] is None else f"{measurement['error']:.1f}"
            )
            paste(im, (575 + 366 * t, y), edit, size=176)
            paste(im, (758 + 366 * t, y), heat(base, edit), row["target"], 176)
        text(d, 26, y + 127, " → ".join(labels) + " px", 17, True)
    text(
        d,
        26,
        1350,
        "Selected examples on new subjects. The pillow edit disappears despite an accurate address. The ashtray edit stays far from the target.",
        16,
        False,
        GRAY,
    )
    im.save(CACHE / "comparison.png")


def chart(records):
    im = Image.new("RGB", (1240, 896), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 38, 28, "Did tracking bring the tint closer?", 34, True)
    text(
        d,
        38,
        86,
        "Mean error per object in pixels. Shorter is better. An invisible edit counts as a 128 px miss.",
        21,
    )
    for x, color, label in [
        (40, GRAY, "Eight-view stereo"),
        (353, ORANGE, "One track"),
        (624, GREEN, "Nearby tracks"),
    ]:
        d.ellipse((x, 149, x + 15, 164), fill=color)
        text(d, x + 25, 146, label, 18, True, color)
    for k in range(0, 41, 5):
        x = 232 + 17 * k
        text(d, x, 192, str(k), 16, False, GRAY, "mt")
        d.line((x, 219, x, 811), fill="#ced8d6")
    text(d, 1198, 191, "Error in px", 17, True, INK, "rt")
    for i, row in enumerate(records):
        y = 242 + 49 * i
        text(d, 38, y, row["class"].replace("_", " ").capitalize(), 17, True, INK, "lm")
        for m, (method, color) in enumerate(
            [("front", GRAY), ("single", ORANGE), ("pooled", GREEN)]
        ):
            amount = row["metrics"][method]["error"]
            x = 232 + 17 * amount
            h = y + 10 * (m - 1)
            d.line((232, h, x, h), fill=color, width=3)
            d.ellipse((x - 4, h - 4, x + 4, h + 4), fill=color)
            text(d, 1019 + 89 * m, y, f"{amount:.2f}", 17, True, color, "rm")
    text(
        d,
        38,
        851,
        "All methods share the decoder. Both tracking methods also see higher-resolution grayscale frames before the first withheld view.",
        16,
        False,
        GRAY,
    )
    im.save(Path(__file__).with_name("orbit.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", action="store_true")
    parser.add_argument("--gallery", action="store_true")
    parser.add_argument("--scene", type=int, default=3, choices=range(12))
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--click", nargs=2, type=float)
    pick.add_argument("--path")
    parser.add_argument("--tint", type=int, nargs=3, default=TINT)
    parser.add_argument("--out", type=Path, default=CACHE / "replay")
    a = parser.parse_args()
    records = json.loads(OUT.read_text())["scenes"]
    if a.chart:
        chart(records)
    if a.gallery:
        gallery(records)
    if a.chart or a.gallery:
        return
    rec = records[a.scene]
    scene, o, r, cams = load(a.scene, rec, split="orbit", cache=CACHE)
    path = a.path or rec["traces"][0]["paths"]["pooled"]
    decision = {}
    if a.click is not None:
        path, decision = track(scene, o, r, cams, a.scene, np.asarray(a.click))
    replay(scene, o, r, cams, path, a.tint, a.out)
    log = a.out.with_suffix(".json")
    payload = json.loads(log.read_text())
    payload.update(scene=rec["id"], sha256=rec["cloud_sha256"], decision=decision)
    log.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    print(path, log)


if __name__ == "__main__":
    main()
