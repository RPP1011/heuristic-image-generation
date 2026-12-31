"""Replay a stored 3D edit from quantized codes and calibration alone."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import anchor, locked, resolve
from . import view3d as v
from .anchor_eval import CACHE, OUT, TINT, compare
from .pair_click import triangulate
from .program import Scene
from .transfer import footprint

INK = "#153346"
GREEN = "#00776c"
ORANGE = "#b64b29"
GRAY = "#536775"
PAPER = "#f7f8f4"


def text(d, x, y, label, size=18, bold=False, color=INK, align="lt"):
    font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
    d.text((x, y), label, fill=color, font=font, anchor=align)


def load(i, rec, *, split="unseen", cache=CACHE):
    with np.load(v.ROOT / f"{split}.npz") as f:
        d = {
            k: f[k]
            for k in (
                "R",
                "T",
                "ids",
                "source_hw",
                "focal_length",
                "principal_point",
                "distortion",
            )
        }
    assert rec["id"] == d["ids"][i]
    with np.load(cache / (rec["id"] + ".npz")) as f:
        cloud, origin, radius = f["cloud"], f["origin"], float(f["radius"])
    if hashlib.sha256(cloud.tobytes()).hexdigest() != rec["cloud_sha256"]:
        raise ValueError("scene code does not match the recorded address")
    return Scene(cloud), origin, radius, [v.camera(d, i, j) for j in range(12)]


def paste(im, xy, a, marker=None, size=168):
    tile = Image.fromarray(a).resize((size, size), Image.Resampling.NEAREST)
    if marker is not None:
        x, y = (np.asarray(marker) + 0.5) * size / 128
        r = 8 * size / 128
        pen = ImageDraw.Draw(tile)
        for width, color in [(4, "#142e45"), (2, "#fff390")]:
            pen.ellipse((x - r, y - r, x + r, y + r), outline=color, width=width)
    im.paste(tile, xy)


def heat(base, edit):
    """Same scale for every panel. A total absolute RGB change of 240 saturates."""
    x = np.minimum(np.abs(base.astype(float) - edit).sum(2) / 240, 1) ** 0.5
    return np.rint([16, 34, 53] + x[..., None] * [232, 129, 28]).astype("uint8")


def replay(scene, origin, radius, cams, path, tint, stem):
    ids = scene.select(path)
    src = [cams[j] for j in v.SOURCE]
    im = Image.new("RGB", (1040, 836), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 22, 17, "One address across four withheld views", 28, True)
    text(
        d,
        22,
        65,
        f"{path}     /     {len(ids)} codes     /     RGB5 increments {tuple(tint)}",
        18,
        False,
        GREEN,
    )
    for i, j in enumerate(v.TARGET):
        base, (edit,) = locked.draw(
            scene.base, origin, radius, src, cams[j], [ids], tint
        )
        x = 22 + i * 252
        text(d, x, 109, f"View {j:02d}", 17, True)
        for k, a in enumerate((base, edit, heat(base, edit))):
            paste(im, (x, 139 + 222 * k), a, size=216)
    text(
        d,
        22,
        807,
        "Top to bottom    /    unedited, tinted, absolute RGB change",
        16,
        False,
        GRAY,
    )
    stem.parent.mkdir(exist_ok=True, parents=True)
    im.save(stem.with_suffix(".png"))
    stem.with_suffix(".json").write_text(
        json.dumps({"path": path, "tint": list(tint), "ids": ids.tolist()}, indent=2)
        + "\n"
    )


def gallery(records):
    cases = [(i, 0) for i in range(len(records))]
    for i, r in enumerate(records):
        absent = [row for row in r["rows"] if row["scores"]["front"]["missing"]]
        if absent:
            cases.append((i, absent[0]["query"]))
    im = Image.new("RGB", (1440, 216 + len(cases) * 193), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 28, 23, "Does the tint follow the surface?", 34, True)
    text(
        d,
        28,
        78,
        "One 3D address per row. Rings show the click and the 8 px evaluation radius. Orange measures absolute RGB change.",
        20,
    )
    for j, s in enumerate(
        (
            "Source render",
            "View A",
            "A with tint",
            "Change A",
            "View B",
            "B with tint",
            "Change B",
        )
    ):
        text(d, 200 + 174 * j, 132, s, 18, True, GREEN)
    for n, (i, k) in enumerate(cases):
        rec = records[i]
        scene, o, r, cams = load(i, rec)
        src = [cams[j] for j in v.SOURCE]
        trace = rec["traces"][k]
        path = trace["paths"]["front"]
        relevant = [row for row in rec["rows"] if row["query"] == k]
        y = 165 + n * 193
        text(d, 28, y + 19, rec["class"].replace("_", " ").capitalize(), 17, True)
        text(
            d,
            28,
            y + 57,
            f"Click {k}   /   {relevant[0]['view']:02d}, {relevant[-1]['view']:02d}",
            16,
            False,
            GRAY,
        )
        text(d, 28, y + 92, path, 17, False, GREEN)
        paste(
            im,
            (200, y),
            resolve.render(scene.base, o, r, src, src[0])[0],
            trace["click"],
        )
        errors = []
        for j, row in enumerate([relevant[0], relevant[-1]]):
            base, (edit,) = locked.draw(
                scene.base, o, r, src, cams[row["view"]], [scene.select(path)], TINT
            )
            check = footprint(base, edit, np.asarray(row["target"]))
            for name in ("error", "fraction"):
                np.testing.assert_allclose(check[name], row["scores"]["front"][name])
            x = 374 + 522 * j
            paste(im, (x, y), base)
            paste(im, (x + 174, y), edit)
            paste(im, (x + 348, y), heat(base, edit), row["target"])
            errors.append("miss" if check["xy"] is None else f"{check['error']:.1f}")
        text(d, 28, y + 127, " / ".join(errors) + " px", 16, True, ORANGE)
    text(
        d,
        28,
        im.height - 34,
        "First and last eligible views of central clicks, followed by the first invisible edit on each affected object. All images decoded from scene codes.",
        16,
        False,
        GRAY,
    )
    im.save(CACHE / "gallery.png")


def chart(records):
    im = Image.new("RGB", (1220, 788), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 34, 29, "Where did the color change land?", 33, True)
    text(
        d,
        34,
        89,
        "Share of absolute change within eight pixels of the intended surface in new camera views",
        21,
    )
    methods = [
        ("nearest_original", "Original system", GRAY),
        ("nearest", "Updated renderer", GREEN),
        ("front", "Updated renderer + near depth", ORANGE),
    ]
    for x, (_, title, color) in zip([38, 334, 665], methods, strict=True):
        d.ellipse((x, 147, x + 14, 161), fill=color)
        text(d, x + 25, 144, title, 18, True, color)
    for a in range(0, 101, 20):
        x = 220 + 7 * a
        d.line((x, 217, x, 691), fill="#c7d5d5", width=1)
        text(d, x, 191, str(a) + "%", 16, False, GRAY, "mt")
    text(d, 1170, 191, "Mean error in px", 16, True, INK, "rt")
    for i, rec in enumerate(records):
        y = 240 + 59 * i
        text(d, 36, y, rec["class"].replace("_", " ").capitalize(), 18, True, INK, "lm")
        for j, (k, _, color) in enumerate(methods):
            x = 220 + 700 * rec["metrics"][k]["fraction"]
            yy = y + (j - 1) * 12
            d.line((220, yy, x, yy), fill=color, width=4)
            d.ellipse((x - 4, yy - 4, x + 4, yy + 4), fill=color)
            text(
                d,
                1014 + 78 * j,
                y,
                f"{rec['metrics'][k]['error']:.1f}",
                17,
                True,
                color,
                "rm",
            )
    text(
        d,
        34,
        724,
        "Each row averages eligible projections. Invisible edits score zero local change and 128 px error.",
        17,
        False,
        GRAY,
    )
    text(
        d,
        34,
        751,
        "Error measures distance from the centroid of the visible change. Colors follow the legend in both panels.",
        17,
        False,
        GRAY,
    )
    im.save(Path(__file__).with_name("anchor.png"))
    audit = {
        m: {
            k: compare(records, "front", m, k)
            for k in ("anchor", "fraction", "error", "missing")
        }
        for m in ("nearest", "nearest_original")
    }
    Path("run/motion_anchor_followup.json").write_text(
        json.dumps(audit, indent=1) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gallery", action="store_true")
    p.add_argument("--chart", action="store_true")
    p.add_argument("--scene", type=int, choices=range(8), default=5)
    p.add_argument("--tint", type=int, nargs=3, default=TINT)
    p.add_argument("--out", type=Path, default=CACHE / "edit")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--click", type=float, nargs=2)
    pick.add_argument("--path")
    p.add_argument(
        "--second",
        nargs=3,
        metavar=("VIEW", "U", "V"),
        help="other observed view and matching pixel for --click",
    )
    args = p.parse_args()
    records = json.loads(OUT.read_text())["scenes"]
    if args.chart:
        chart(records)
    if args.gallery:
        gallery(records)
    if args.chart or args.gallery:
        return
    rec = records[args.scene]
    scene, o, r, cams = load(args.scene, rec)
    path = args.path or rec["traces"][0]["paths"]["front"]
    if args.second is not None:
        j = int(args.second[0])
        if j not in v.SOURCE[1:] or args.click is None:
            p.error("a second click needs --click and a distinct source camera")
        path, info = triangulate(
            cams[0], cams[j], args.click, list(map(float, args.second[1:])), o, r
        )
        print(json.dumps(info))
    elif args.click is not None:
        path, info = anchor.vote(scene.base, o, r, cams[0], args.click)
        print(json.dumps(info))
    replay(scene, o, r, cams, path, args.tint, args.out)
    print(rec["id"], path, args.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
