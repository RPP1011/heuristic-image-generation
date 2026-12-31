"""Diagnostic statistics and contact sheets. No image or model selection."""

import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from discovery.hidden import interval
from discovery.review import SET, tasks

from .generate import ROOT

OLD = Path("run/discovery")
LABELS = ["blank", "fine", "coarse", "blocking"]


def features(image):
    gray = cv2.cvtColor(image.astype("f"), cv2.COLOR_RGB2GRAY)
    std = gray.reshape(16, 16, 16, 16).std((1, 3))
    blank = (std < 2).mean()

    def rms(r):
        high = gray - cv2.GaussianBlur(gray, (0, 0), r)
        return np.sqrt(np.mean(high * high))

    dx = abs(np.diff(gray, axis=1))
    dy = abs(np.diff(gray, axis=0)).T
    cols = (np.arange(255) + 1) % 4 == 0
    diff = dx + dy
    blocking = diff[:, cols].mean() / max(1e-5, diff[:, ~cols].mean())
    return np.array([blank, rms(1), rms(4), blocking], float)


def photos():
    import pyarrow.parquet as pq

    source = next(Path("cache/knowledge").glob("val-00000-of-00002-*.parquet"))
    raw = pq.ParquetFile(source)
    ids = []
    values = []
    for batch in raw.iter_batches(40, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            pic = cv2.imdecode(
                np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR
            )[:, :, ::-1]
            h, w = pic.shape[:2]
            size = min(h, w)
            y = (h - size) // 2
            x = (w - size) // 2
            photo = cv2.resize(
                pic[y : y + size, x : x + size],
                (256, 256),
                interpolation=cv2.INTER_AREA,
            )
            ids.append(str(row["image_id"]))
            values.append(features(photo))
        if len(ids) >= 400:
            break
    assert len(set(ids)) == 400 and not set(ids) & (
        set(SET["train"]) | {uid for batch in SET["lessons"].values() for uid in batch}
    )
    with source.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    np.savez_compressed(
        ROOT / "validation.npz", ids=ids, features=values, fields=LABELS, sha=sha
    )
    return np.stack(values)


def collect(root=ROOT, old_root=OLD):
    current = json.loads((root / "manifest.json").read_text())
    keyfile = json.loads((OLD / "key.json").read_text())
    previous = (
        keyfile
        if old_root == OLD
        else json.loads((old_root / "manifest.json").read_text())
    )
    suite = tasks()
    group = defaultdict(lambda: defaultdict(list))
    rows = {}
    with (
        zipfile.ZipFile(old_root / "images.zip") as prior,
        zipfile.ZipFile(root / "images.zip") as arc,
    ):
        for key, (kind, terms, seed) in suite.items():
            assert keyfile[key]["terms"] == terms and keyfile[key]["seed"] == seed
            results = []
            for archive, manifest in [(prior, previous), (arc, current)]:
                raw = archive.read(key + ".png")
                assert hashlib.sha256(raw).hexdigest() == manifest[key]["sha256"]
                results.append(features(np.asarray(Image.open(io.BytesIO(raw)))))
            group[kind][seed if kind == "pair" else terms[0]].append(results)
            rows[key] = np.stack(results)
    np.savez_compressed(
        root / "stats.npz", ids=list(rows), values=list(rows.values()), fields=LABELS
    )
    report = {}
    for kind, units in group.items():
        values = np.array([np.mean(rows, 0) for rows in units.values()])
        report[kind] = {
            "units": len(units),
            "old": interval(values[:, 0]),
            "new": interval(values[:, 1]),
            "difference": interval(values[:, 1] - values[:, 0]),
        }
    return report


def sheet(arc, ids, rows, cols, width, title, old=None):
    scale = 2 if old else 1
    image = Image.new(
        "RGB", (32 + cols * (width * scale + 12), 94 + rows * (width + 32)), "#f4f2ec"
    )
    draw = ImageDraw.Draw(image)

    def text(x, y, msg, pt):
        draw.text((x, y), msg, font=ImageFont.load_default(size=pt), fill="#123933")

    text(16, 13, title, 24)
    text(
        16,
        47,
        "Previous and new   /   Same prompt and seed   /   All subjects"
        if old
        else "All outputs in frozen order   /   Each label includes its seed",
        16,
    )
    assert len(ids) <= rows * cols
    for i, (key, caption) in enumerate(ids):
        x, y = 16 + (i % cols) * (width * scale + 12), 82 + (i // cols) * (width + 32)
        for a in [old, arc] if old else [arc]:
            img = Image.open(io.BytesIO(a.read(key + ".png")))
            image.paste(img.resize((width, width), Image.Resampling.LANCZOS), (x, y))
            x += width
        text(x - width * scale, y + width + 3, caption, 14)
    return image


def galleries(root=ROOT, old_root=OLD):
    suite = tasks()
    lookup = {(tuple(terms), s): k for k, (_, terms, s) in suite.items()}
    words = SET["words"] + list(SET["lessons"])
    seed = SET["seeds"][0]
    with (
        zipfile.ZipFile(old_root / "images.zip") as old,
        zipfile.ZipFile(root / "images.zip") as new,
    ):
        for j, s in enumerate(SET["seeds"]):
            items = [(lookup[(w,), s], f"{w} / {s}") for w in words]
            if s == seed:
                sheet(
                    new, items, 16, 5, 134, f"Single subjects   /   Seed {s}", old
                ).save(root / "comparison.png")
            sheet(
                new,
                items,
                10,
                8,
                156,
                f"All 64 original and 16 new terms   /   Seed {s}",
            ).save(root / f"singles-{j}.png")
        for j in range(4):
            pairs = SET["pairs"][50 * j : 50 * j + 50]
            items = [
                (lookup[((a, r, b), s)], f"{a} {r} {b} / {s}") for a, r, b, s in pairs
            ]
            sheet(
                new,
                items,
                9,
                6,
                225,
                f"Pair reversals   /   {25 * j + 1} to {25 * j + 25} of 100",
            ).save(root / f"pairs-{j}.png")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    ref = (
        photos()
        if not (ROOT / "validation.npz").exists()
        else np.load(ROOT / "validation.npz")["features"]
    )
    report = {"fields": LABELS, "coco_validation": interval(ref), "groups": collect()}
    (ROOT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    galleries()
