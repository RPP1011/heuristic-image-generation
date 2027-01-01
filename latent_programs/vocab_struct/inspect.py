"""Generate a review sheet using the ordinary scene renderer."""

import json
from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tabby.program import apply, poly, signal, transform

from .build import ROOT, entries

OUTPUT = ROOT / "run/vocab_struct"
FONTS = ROOT / "tabby/fonts"

# COCO train2017 IDs, including partial views. Checked against the teacher
# roster and source manifests, separate from manual paper illustrations.
PHOTOS = {
    "bus": 23203,
    "snowboarder": 58481,
    "dinghy": 76107,
    "buoy": 76107,
    "soup": 6800,
    "airplane": 12138,
    "bird": 40971,
    "giraffe": 68203,
    "pizza": 15203,
    "clock": 15073,
    "laptop": 20481,
    "zebra": 75778,
}


def provenance(name):
    if name in PHOTOS:
        return {
            "origin": "COCO train2017 with manual geometry and fitted appearance",
            "image_id": PHOTOS[name],
        }
    if name in ("red_panda", "cat"):
        return {"origin": "DreamLite2 generated reference with guided fit"}
    if name == "woman":
        return {"origin": "DreamLite2 generated reference with manual construction"}
    return {"origin": "programmed illustration"}


def mounted(part):
    """Frame the complete subject on plain paper with one visibility pass."""
    pts = np.concatenate(
        [apply(transform(o["parent"], part["groups"]), poly(o)) for o in part["surfaces"].values()]
    )
    center = (pts.min(0) + pts.max(0)) / 2
    scene = deepcopy(part)
    scene["groups"]["world"] = {
        "pivot": center.tolist(),
        "shift": (128 - center).tolist(),
        "scale": float(216 / np.ptp(pts, axis=0).max()),
    }
    scene["groups"]["ground"] = {"pivot": [128, 128]}
    scene["surfaces"]["_paper"] = {
        "parent": "ground",
        "depth": min(o["depth"] for o in part["surfaces"].values()) - 1,
        "outline": [-1, -1, 257, -1, 257, 257, -1, 257],
        "tilt": False,
        "tone": {"base": [245, 243, 234]},
    }
    return scene


def sheet(record, path, title, cols=7, n=154):
    xstep, ystep = n + 14, n + 38
    count = len(record)
    img = Image.new("RGB", (cols * xstep + 14, ((count + cols - 1) // cols) * ystep + 62), "#f5f3ea")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONTS / "OpenSans-Bold.ttf"), 14)
    heading = ImageFont.truetype(str(FONTS / "OpenSans-Bold.ttf"), 19)
    draw.text((15, 13), title, fill="#144c50", font=heading)
    for i, (name, part) in enumerate(record.items()):
        x = 14 + i % cols * xstep
        y = 52 + i // cols * ystep
        scene = mounted(part)
        pixels = signal(scene, size=n).round().astype("uint8")
        img.paste(Image.fromarray(pixels), (x, y))
        draw.text((x + n / 2, y + n), name.replace("_", " "), fill="#164243", font=font, anchor="mt")
        print(name, len(scene["surfaces"]) - 1, flush=True)
    img.save(path)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data = entries()
    sheet(
        {k: v["scene"] for k, v in data.items()},
        OUTPUT / "subjects.png",
        "Shared structural subjects  /  One view per entry",
    )
    rows = {
        k: {
            "source": v["source"],
            **provenance(k),
            "groups": len(v["scene"]["groups"]) - 1,
            "surfaces": len(v["scene"]["surfaces"]),
            "bytes": len(json.dumps(v, separators=(",", ":")).encode()),
        }
        for k, v in data.items()
    }
    (OUTPUT / "subjects.json").write_text(json.dumps(rows, indent=2) + "\n")
