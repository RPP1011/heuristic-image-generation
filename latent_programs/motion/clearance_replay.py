"""Inspect visibility on the same point IDs across arbitrary query orders."""

import argparse
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import clearance, locked, source
from . import view3d as v
from .anchor_replay import GRAY, GREEN, ORANGE, PAPER, heat, text
from .clearance_eval import CACHE, OUT, TINT, digest
from .occlusion_movi import FRAMES
from .return_eval import measure


def load(rec):
    with np.load(CACHE / (rec["key"] + "_model.npz")) as f:
        cloud, o, r = f["cloud"], f["o"], float(f["r"])
        fields = {k: f[k] for k in v.Camera.__annotations__}
        cams = [
            v.Camera(
                **{k: float(a[i]) if k == "k1" else a[i] for k, a in fields.items()}
            )
            for i in range(12)
        ]
    if digest(cloud) != rec["hash"]:
        raise ValueError("point bytes differ from the published trace")
    return cloud, o, r, [cams[k] for k in v.SOURCE], cams


def command(code):
    if len(code) != 10 or len(bytes.fromhex(code)) != 5:
        raise ValueError("expected five bytes in hex")
    return {"path": "!" + code[:6] + "/64", "direction": code[6:]}


def encode(cmd):
    return cmd["path"][1:7] + cmd["direction"]


def replay(rec, cmd, out, rule, tint):
    cloud, o, r, src, cams = load(rec)
    out.mkdir(exist_ok=True, parents=True)
    result = {
        "key": rec["key"],
        "command": encode(cmd),
        "tint": list(tint),
        "frames": [],
    }
    for j in v.TARGET:
        base, edit, trace = clearance.draw(
            cloud, o, r, src, cams[j], cmd, rule=rule, tint=tint
        )
        if result["frames"]:
            assert trace["ids"] == result["frames"][0]["ids"]
        Image.fromarray(np.hstack([base, edit, heat(base, edit)])).save(
            out / f"view_{j:02d}.png"
        )
        result["frames"].append({"view": j, **trace})
    (out / "trace.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
    print(rec["key"], encode(cmd), [a["show"] for a in result["frames"]], out)


def chart(report):
    im = Image.new("RGB", (1150, 610), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 32, 25, "Can a hidden edit return in the right place?", 32, True)
    text(
        d,
        32,
        80,
        "Change from the previous rule on the same tracked scene   /   Percentage points, 95% paired intervals",
        19,
        color=GRAY,
    )
    for i, (name, label) in enumerate(
        (("photos", "uCO3D   /   36 subjects"), ("movi", "MOVi-E   /   15 scenes"))
    ):
        x = 34 + i * 565
        text(d, x, 145, label, 22, True)
        diffs = report["summary"][name]["differences"]["combined-previous"]
        for h, (metric, title) in enumerate(
            [
                ("reject93", "Reject at 93% recall"),
                ("quiet", "Hidden and quiet"),
                ("hit", "Visible hit"),
                ("balanced", "Balanced"),
                ("success", "Successful return"),
            ]
        ):
            y = 222 + h * 62
            item = diffs[metric]
            delta = item["mean"] * 100
            color = GREEN if delta > 0 else ORANGE
            low, high = np.array(item["ci"]) * 100
            text(d, x, y, title, 17, align="lm")
            text(d, x + 530, y, f"{delta:+.1f}", 18, True, color, "rm")
            scale = 120 / 40
            zero = x + 330
            d.line((zero - 120, y, zero + 120, y), fill="#d6dfdd", width=2)
            d.line((zero, y - 20, zero, y + 20), fill=GRAY, width=1)
            d.line((zero + low * scale, y, zero + high * scale, y), fill=color, width=4)
            mid = zero + delta * scale
            d.ellipse((mid - 6, y - 6, mid + 6, y + 6), fill=color)
        for pos, lbl in [(-120, "−40"), (0, "0"), (120, "+40")]:
            text(d, zero + pos, 509, lbl, 15, color=GRAY, align="mt")
    text(
        d,
        32,
        564,
        "Each metric averages eligible scenes. Return requires a quiet hidden view followed by a visible hit.",
        18,
        color=GRAY,
    )
    im.save(Path(__file__).with_name("clearance.png"))


def picks(scenes):
    """Find both better and worse cases, ordered by strength of available tint."""
    audit = json.loads(OUT.with_name("motion_clearance_checks.json").read_text())
    counts = {
        (s["key"], a["view"], a["query"]): a["closer"]
        for s in audit["scenes"]
        for a in s["hidden"]
    }
    for domain in ("photo", "movi"):
        seen = set()
        cases = []
        for rec in scenes:
            if rec["domain"] != domain:
                continue
            for a, b in rec["report"]["pairs"]:
                hide, back = rec["rows"][a], rec["rows"][b]

                def win(rule, hide=hide, back=back):
                    return (
                        (
                            hide["scores"][rule] < clearance.CUT[rule]
                            or hide["new"]["peak"] < 8
                        )
                        and back["scores"][rule] >= clearance.CUT[rule]
                        and back["new"]["local"] >= 8
                    )

                results = (win("previous"), win("combined"))
                strength = min(hide["new"]["peak"], back["new"]["local"])
                cases.append((strength, results, rec, hide, back))
        for status, label in [
            ((False, True), "Gain"),
            ((True, False), "Loss"),
            ((False, False), "Miss"),
            ((True, True), "Both pass"),
        ]:
            options = [p for p in cases if p[1] == status]
            if domain == "photo":
                strong = [
                    p
                    for p in options
                    if counts[p[2]["key"], p[3]["view"], p[3]["query"]] >= 3
                ]
                if status == (False, True) and strong:

                    def support(p, counts=counts):
                        return counts[p[2]["key"], p[3]["view"], p[3]["query"]]

                    central = [p for p in strong if p[3]["query"] == 0]
                    if central:
                        _, _, rec, hide, back = max(central, key=support)
                        yield label + " (central)", rec, hide, back
                        seen.add(rec["key"])
                    _, _, rec, hide, back = max(strong, key=support)
                    yield label + " (strong)", rec, hide, back
                    seen.add(rec["key"])
                if status != (False, True) and strong:
                    options = strong
            if options:
                _, _, rec, hide, back = max(
                    options, key=lambda p: (p[2]["key"] not in seen, p[0])
                )
                seen.add(rec["key"])
                yield (
                    label
                    + (
                        " (ambiguous)"
                        if domain == "photo"
                        and counts[rec["key"], hide["view"], hide["query"]] < 3
                        else ""
                    ),
                    rec,
                    hide,
                    back,
                )


def png(image):
    data = io.BytesIO()
    Image.fromarray(image).save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def gallery(report):
    selected = list(picks(report["scenes"]))
    need = {rec["id"] for _, rec, _, _ in selected if rec["domain"] == "movi"}
    refs = {
        a["id"]: a["rgb"][list(FRAMES)]
        for a in source.scenes("test", 8)
        if a["id"] in need
    }
    examples = []
    for label, rec, hide, back in selected:
        cloud, o, r, src, cams = load(rec)
        k = hide["query"]
        cmd = rec["commands"][k]
        ids = clearance.select(cloud, o, r, src, command(encode(cmd)))
        np.testing.assert_array_equal(ids, cmd["ids"])
        if rec["domain"] == "photo":
            with np.load(CACHE / (rec["key"] + "_views.npz")) as f:
                rgb = f["rgb"]
        else:
            rgb = refs[rec["id"]]
        frames = []
        for row in (hide, back):
            j = row["view"]
            base, (edit,) = locked.draw(cloud, o, r, src, cams[j], [ids], TINT)
            decision = clearance.decide(
                cloud, o, r, src, cams[j], cmd["path"], cmd["direction"]
            )
            for rule, x in decision["scores"].items():
                np.testing.assert_allclose(x, row["scores"][rule], atol=1e-6)
            check = measure(base, edit, np.array(row["target"]))
            assert (
                check["local"] == row["new"]["local"]
                and check["peak"] == row["new"]["peak"]
            )
            frames.append(
                {
                    "frame": rec["detail"]["frames"][j],
                    "photo": png(rgb[j]),
                    "base": png(base),
                    "edit": png(edit),
                    "heat": png(heat(base, edit)),
                    "blank": png(heat(base, base)),
                    "xy": row["target"],
                    **check,
                    **decision,
                }
            )
        examples.append(
            {
                "key": rec["key"],
                "case": label,
                "code": encode(cmd),
                "query": k,
                "ids": cmd["ids"],
                "frames": frames,
            }
        )
        print(label, rec["key"], k, encode(cmd), hide["view"], back["view"])
    data = {"cuts": clearance.CUT, "examples": examples}
    template = Path(__file__).with_name("clearance.html").read_text()
    (CACHE / "inspect.html").write_text(
        template.replace("/*DATA*/", json.dumps(data, allow_nan=False))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", action="store_true")
    p.add_argument("--gallery", action="store_true")
    p.add_argument("--scene")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--query", type=int, default=0)
    g.add_argument("--code")
    p.add_argument("--rule", choices=clearance.CUT, default="combined")
    p.add_argument("--tint", type=int, nargs=3, default=TINT)
    p.add_argument("--out", type=Path, default=CACHE / "replay")
    args = p.parse_args()
    cv2.setNumThreads(1)
    report = json.loads(OUT.read_text())
    if args.chart:
        chart(report)
    if args.gallery:
        gallery(report)
    if args.scene:
        rec = next(a for a in report["scenes"] if a["key"] == args.scene)
        cmd = command(args.code) if args.code else rec["commands"][args.query]
        replay(rec, cmd, args.out, args.rule, args.tint)
