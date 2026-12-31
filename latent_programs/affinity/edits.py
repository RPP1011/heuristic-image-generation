"""Move the largest region on every first subject and measure the edit footprint."""

import io
import json
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from contours.focus import ROOT as PREVIOUS
from discovery.geometry import corners, decode
from discovery.review import tasks

from .generate import ROOT, plan, translate


def affected(z, index):
    g = z["groups"][1]
    selected = g["regions"][index]
    mask = np.zeros((256, 256), bool)
    for p, k in zip(g["parts"], g["regions"], strict=True):
        if k == selected:
            quad = corners(g, p, {})
            x, y = (4 * np.floor(quad.min(0) / 4)).clip(0, 256).astype(int)
            right, bottom = (4 * np.ceil(quad.max(0) / 4)).clip(0, 256).astype(int)
            mask[y:bottom, x:right] = True
    return mask


def png(rgb):
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, format="PNG")
    return f.getvalue()


def intervene(item, planner=plan):
    key, (_, terms, seed), data = item
    cv2.setNumThreads(1)
    z = planner(" ".join(terms), seed)
    labels = z["groups"][1]["regions"]
    counts = Counter(labels)
    selected = max(counts, key=counts.get)
    index = labels.index(selected)
    updated = translate(z, 1, index, 8, -6)
    a, b = z["groups"], updated["groups"]
    assert a[0] == b[0] and a[2:] == b[2:]
    for p, q, k in zip(a[1]["parts"], b[1]["parts"], labels, strict=True):
        assert q == ({**p, "x": p["x"] + 8, "y": p["y"] - 6} if k == selected else p)
    original = np.array(Image.open(io.BytesIO(data)))
    result = decode(updated)
    diff = (original != result).any(2)
    src = affected(z, index)
    union = src | affected(updated, index)
    summary = {
        "regions": len(counts),
        "index": index,
        "members": counts[selected],
        "total": len(labels),
        "changed": int(diff.sum()),
        "outside": int((diff & ~union).sum()),
        "covered": int(union.sum()),
    }
    highlight = None
    if int(key[1:]) < 6:
        marked = (original * 0.38).astype("uint8")
        marked[src] = original[src]
        highlight = png(marked)
    return key, summary, png(result), highlight


def main(root=ROOT, previous_root=PREVIOUS, planner=plan):
    suite = tasks()
    sheet = Image.new("RGB", (1096, 6 * 295 + 104), "#f4f2ec")
    draw = ImageDraw.Draw(sheet)

    def text(x, y, msg, size):
        draw.text((x, y), msg, fill="#123933", font=ImageFont.load_default(size=size))

    text(18, 12, "Moving a learned region   /   First six prompts in frozen order", 24)
    for j, label in enumerate(
        [
            "Prior generator",
            "New generator",
            "Selected footprint",
            "Move right 8 and up 6",
        ]
    ):
        text(18 + 266 * j, 52, label, 17)
    report = {}
    with (
        zipfile.ZipFile(root / "images.zip") as current,
        zipfile.ZipFile(previous_root / "images.zip") as previous,
        zipfile.ZipFile(root / "edited.zip", "w") as edited,
        ProcessPoolExecutor(max_workers=3) as pool,
    ):
        jobs = [(k, v, current.read(k + ".png")) for k, v in suite.items()]
        for i, (k, summary, data, highlight) in enumerate(
            pool.map(partial(intervene, planner=planner), jobs, chunksize=3)
        ):
            edited.writestr(zipfile.ZipInfo(k + ".png"), data)
            report[k] = summary
            if i < 6:
                _, terms, seed = suite[k]
                title = f"{k}   /   {' '.join(terms)}   /   {seed}      ·      {summary['members']} of {summary['total']} cells moved"
                text(18, 85 + 295 * i, title, 16)
                for j, b in enumerate(
                    [
                        previous.read(k + ".png"),
                        current.read(k + ".png"),
                        highlight,
                        data,
                    ]
                ):
                    sheet.paste(
                        Image.open(io.BytesIO(b)), (18 + 266 * j, 110 + 295 * i)
                    )
            if (i + 1) % 100 == 0:
                print(i + 1, flush=True)
    (root / "edits.json").write_text(json.dumps(report, indent=1) + "\n")
    sheet.save(root / "edits.png")
    for name in ["regions", "members", "changed", "outside"]:
        v = [r[name] for r in report.values()]
        print(name, min(v), float(np.median(v)), max(v), v.count(0))


if __name__ == "__main__":
    main()
