"""Build editable context plates after visual groups are frozen.

Object annotations are used only in this stage for removing existing subjects.
"""

import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter

from codec import encode, heldout
from regions.fit import ARCHIVE, ATLAS
from regions.lvis import read_data
from regions.sources import ZIP
from scenery.discover import BOOK, histogram
from scenery.extract import ROOT
from scenery.inpaint import fill
from scenery.words import _document

INDEX = Path("run/scene_plates.json")
BANK = ROOT / "plates.npz"


def patches(photos):
    import pyarrow.parquet as pq

    left = set(photos)
    for index in range(40):
        source = pq.ParquetFile(f"data/coco{index:02d}.parquet")
        check = set(source.read(columns=["image_id"]).column(0).to_pylist())
        if not check & left:
            continue
        for batch in source.iter_batches(96, columns=["image_id", "image"]):
            for k, i in enumerate(batch.column("image_id").to_pylist()):
                if i in left:
                    with Image.open(
                        io.BytesIO(batch.column("image")[k].as_py()["bytes"])
                    ) as im:
                        yield i, im.convert("RGB")
                    left.remove(i)
    assert not left


def removal(meta, anns):
    """Drop any grid cell touching an annotation, with a one-cell halo."""
    mask = Image.new("1", (256, 256))
    draw = ImageDraw.Draw(mask)
    for a in anns:
        if a["iscrowd"]:
            raise ValueError("crowd mask not supported")
        for poly in a["segmentation"]:
            xy = np.asarray(poly).reshape(-1, 2) * 256 / [meta["width"], meta["height"]]
            draw.polygon(xy.ravel().tolist(), fill=1)
    covered = np.asarray(mask).reshape(64, 4, 64, 4).any((1, 3))
    return maximum_filter(covered, size=3)


def choose(a):
    d = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    meta = {im["id"]: im for im in d["images"]}
    ann = defaultdict(list)
    for obj in d["annotations"]:
        ann[obj["image_id"]].append(obj)
    ids = a["ids"]
    z = a["motifs"]
    x = np.hstack([histogram(z), histogram(z, spatial=True)])
    centers = np.load(BOOK)["spatial_scene"]
    distance = ((x - centers[a["spatial"]]) ** 2).sum(1)
    exclude = set(map(int, json.loads(ATLAS.read_text())["sources"]))
    rows = {}
    for group in range(24):
        pool = np.flatnonzero((a["spatial"] == group) & ~heldout(ids))
        options = []
        for j in pool[distance[pool].argsort()]:
            i = int(ids[j])
            if i in exclude or not ann[i] or any(v["iscrowd"] for v in ann[i]):
                continue
            im = meta[i]
            if min(im["width"], im["height"]) < 250:
                continue
            r = max(ann[i], key=lambda item: item["area"])
            box = np.array(r["bbox"]) / ([im["width"], im["height"]] * 2)
            x0, y0, w, h = box
            if min(x0, y0, 1 - x0 - w, 1 - y0 - h) < 0.015 or max(w, h) < 0.13:
                continue
            missing = removal(im, ann[i])
            if missing.mean() > 0.35:
                continue
            cost = (
                distance[j]
                + 0.7 * missing.mean()
                + 0.55 * abs(x0 + w / 2 - 0.5)
                + 0.24 * abs(y0 + h - 0.73)
                + 0.25 * abs(max(w, h) - 0.35)
            )
            options.append((float(cost), i, box, missing))
            if len(options) == 40:
                break
        for cost, i, box, missing in sorted(options)[:3]:
            rows[i] = {
                "context": group,
                "box": box.tolist(),
                "removed": float(missing.mean()),
                "cost": cost,
                "photo": meta[i],
                "annotations": [r["id"] for r in ann[i]],
            }
    return rows


def terms(a):
    caps = defaultdict(list)
    for r in read_data(ZIP, ARCHIVE, "annotations/captions_train2017.json")[
        "annotations"
    ]:
        caps[r["image_id"]].append(r["caption"])
    groups = [Counter() for _ in range(24)]
    sizes = np.zeros(24)
    for i, g in zip(a["ids"], a["spatial"]):
        if not heldout(i):
            groups[g].update(_document(caps[i]))
            sizes[g] += 1
    total = sum(groups, Counter())
    scores = {}
    for word, n in sorted(total.items()):
        if n < 40:
            continue
        count = np.array([c[word] for c in groups])
        expected = sizes * n / sizes.sum()
        scores[word] = np.log((count + 5) / (expected + 5)).round(5).tolist()
    return scores


def main(materialize):
    d = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    if materialize:
        index = json.loads(INDEX.read_text())
        rows = {int(k): v for k, v in index["plates"].items()}
    else:
        a = dict(np.load(ROOT / "assignments.npz"))
        rows = choose(a)
        index = {"plates": rows, "terms": terms(a), "licenses": d["licenses"]}
        INDEX.write_text(json.dumps(index, indent=1) + "\n")
    print(len(rows), "plates", Counter(v["context"] for v in rows.values()), flush=True)
    ann = {r["id"]: r for r in d["annotations"]}
    book = np.load("run/book.npy")
    bank = {}
    for i, photo in patches(rows):
        r = rows[i]
        m = removal(r["photo"], [ann[k] for k in r["annotations"]])
        grid = encode(
            np.asarray(photo.resize((256, 256), Image.Resampling.LANCZOS))[None], book
        )[0]
        bg, donors = fill(grid, m)
        assert not m[tuple(donors.transpose(2, 0, 1))].any()
        assert np.array_equal(bg, grid[tuple(donors.transpose(2, 0, 1))])
        bank["c" + str(i)] = bg
        bank["d" + str(i)] = donors.astype(np.uint8)
        bank["m" + str(i)] = np.packbits(m)
    BANK.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(BANK, **bank)
    print(BANK.stat().st_size, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--materialize", action="store_true")
    main(p.parse_args().materialize)
