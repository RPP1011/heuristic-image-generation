"""Measure geometry stability, and show strict and detailed outputs at the same viewport."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def matches(rows, test, foil=False):
    total = proposed = matched = 0
    for i, r in enumerate(rows):
        ref = r["structure"].get("panels", [])
        candidates = rows[(i + int(foil)) % len(rows)][test].get("panels", []).copy()
        total += len(ref)
        proposed += len(candidates)
        for a in ref:
            x, y = a["position"]
            if test == "mirror":
                x = 256 - x
            for b in candidates:
                if (
                    max(abs(np.subtract([x, y, *a["size"]], b["position"] + b["size"])))
                    <= 4
                ):
                    matched += 1
                    candidates.remove(b)
                    break
    return {"hits": matched, "original": total, "proposed": proposed}


def report(rows):
    return {
        "frames": len(rows),
        "empty": sum(not r["structure"] and not r["names"] for r in rows),
        "named": sum(bool(r["names"]) for r in rows),
        "median_bytes": float(np.median([r["bytes"] for r in rows])),
        "split": sum("split" in r["structure"] for r in rows),
        "repeats": sum("repeats" in r["structure"] for r in rows),
        "with_panels": sum("panels" in r["structure"] for r in rows),
        "inverted": matches(rows, "inverted"),
        "mirror": matches(rows, "mirror"),
        "wrong_frame": matches(rows, "mirror", True),
        "identical_after_inversion": sum(
            r["structure"] == r["inverted"] for r in rows if r["structure"]
        ),
    }


def sheet(root, ids, name):
    width = 256
    cards = []
    for uid in ids:
        a = root / "full" / str(uid)
        b = root / "structure" / str(uid)
        src = Image.open(a / "observed.png")
        w, h = src.size
        l, t = (256 - w) // 2, (256 - h) // 2
        detail = Image.open(a / "decoded.png").crop((l, t, l + w, t + h))
        strict = Image.open(b / "decoded.png").crop((l, t, l + w, t + h))
        cards.append((uid, src, detail, strict))
    out = Image.new(
        "RGB", (3 * width + 56, 54 + sum(c[1].height + 32 for c in cards)), "#f5f3ee"
    )
    d = ImageDraw.Draw(out)
    try:
        heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        heading = font = ImageFont.load_default()
    for j, label in enumerate(["Input frame", "Detail enabled", "Structure only"]):
        d.text((14 + j * (width + 14), 12), label, font=heading, fill="#183237")
    y = 48
    for uid, *images in cards:
        for j, im in enumerate(images):
            x = 14 + j * (width + 14)
            out.paste(im, (x + (width - im.width) // 2, y))
            if j == 0:
                caption = "COCO " + str(uid)
            else:
                p = (
                    root
                    / ("full" if j == 1 else "structure")
                    / str(uid)
                    / "latent.json"
                )
                caption = f"{len(json.dumps(json.loads(p.read_bytes()), separators=(',', ':')).encode()):,} bytes"
            d.text((x, y + im.height + 4), caption, font=font, fill="#374449")
        y += im.height + 32
    out.save(root / name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    data = json.loads((root / "structure/audit.json").read_bytes())
    result = {"indoor": report(data[:18]), "other": report(data[18:36])}
    (root / "structure/summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    sheet(root, [44138, 49573, 57673, 69768, 10008], "structure-comparison.png")
    for i, key in enumerate(("indoor", "other")):
        sheet(
            root, [r["uid"] for r in data[18 * i : 18 * i + 18]], key + "-structure.png"
        )
