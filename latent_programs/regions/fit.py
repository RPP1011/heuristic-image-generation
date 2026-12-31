"""Fit and rematerialize a nonparametric dictionary of quantized object regions."""

import argparse
import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from codec import encode, heldout
from regions.sources import ZIP

ATLAS = Path("run/region_atlas.json")
BANK = Path("cache/regions/bank.npz")
ARCHIVE = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"


def mask(a, width, height):
    x, y, w, h = a["bbox"]
    out = Image.new("L", (width, height))
    pen = ImageDraw.Draw(out)
    for poly in a["segmentation"]:
        pen.polygon(
            [
                ((u - x) * width / w, (v - y) * height / h)
                for u, v in zip(poly[::2], poly[1::2])
            ],
            fill=255,
        )
    return out


def quality(a, im):
    x, y, w, h = a["bbox"]
    area = a["area"]
    if min(w, h) < 21 or area < 900:
        return 0
    edges = sum([x < 2, y < 2, x + w >= im["width"] - 2, y + h >= im["height"] - 2])
    return (
        min(area, 45000) ** 0.42
        * (area / (w * h)) ** 0.4
        * 0.31**edges
        / len(a["segmentation"]) ** 0.8
    )


def modes(options):
    # Work on a quality-ranked shortlist, at most one instance per photo.
    top = []
    used = set()
    for q, a in sorted(options, key=lambda t: (-t[0], t[1]["id"])):
        if a["image_id"] not in used:
            top.append((q, a))
            used.add(a["image_id"])
            if len(top) == 120:
                break
    desc = []
    for q, a in top:
        w, h = a["bbox"][2:]
        m = mask(a, 48, 48).resize((12, 12), Image.Resampling.BOX)
        desc.append(np.r_[np.asarray(m).ravel() / 255, 3 * math.log(w / h)])
    x = np.asarray(desc)
    # Farthest-first seeds followed by deterministic Lloyd iterations.
    centers = [x[0]]
    for _ in range(min(len(top), 8) - 1):
        d = ((x[:, None] - centers) ** 2).sum(2).min(1)
        if d.max() < 1e-8:
            break
        centers.append(x[d.argmax()])
    for _ in range(12):
        dist = ((x[:, None] - centers) ** 2).sum(2)
        groups = dist.argmin(1)
        centers = [
            x[groups == j].mean(0) if j in groups else c for j, c in enumerate(centers)
        ]
    rows = []
    for j, c in enumerate(centers):
        indices = np.flatnonzero(groups == j)
        if len(indices):
            i = min(
                indices,
                key=lambda i: (
                    ((x[i] - c) ** 2).sum() + 12 * (1 - top[i][0] / top[0][0])
                ),
            )
            q, a = top[i]
            rows.append(
                {
                    "annotation": a["id"],
                    "image": a["image_id"],
                    "mass": len(indices),
                    "quality": round(q, 4),
                    "bbox": a["bbox"],
                }
            )
    return sorted(rows, key=lambda r: -r["mass"])


def select(anns, images, names):
    ids = np.array(sorted(images))
    valid = {i for i in ids[~heldout(ids)] if images[i]["license"] in (4, 7, 9, 10)}
    opts = defaultdict(list)
    for a in anns.values():
        i = a["image_id"]
        if (
            i in valid
            and not a["iscrowd"]
            and isinstance(a["segmentation"], list)
            and a["segmentation"]
        ):
            q = quality(a, images[i])
            if q:
                opts[names[a["category_id"]]].append((q, a))
    print(
        "eligible photos",
        len(valid),
        "eligible instances",
        sum(map(len, opts.values())),
        "fewest",
        sorted((len(v), k) for k, v in opts.items())[:5],
    )
    if set(opts) != set(names.values()):
        raise ValueError("Missing categories")
    return {label: modes(opts[label]) for label in sorted(opts)}


def tokenize(photo, a, book):
    from scipy.ndimage import distance_transform_edt

    x, y, w, h = a["bbox"]
    W, H = [4 * max(1, round(48 * t / max(w, h))) for t in (w, h)]
    crop = photo.crop((round(x), round(y), round(x + w), round(y + h)))
    rgb = np.asarray(crop.resize((W, H), Image.Resampling.LANCZOS))
    alpha = np.asarray(mask(a, W, H)) > 0
    # Extend boundary colors through mixed cells. Discard all hidden cells.
    nearest = distance_transform_edt(
        ~alpha, return_distances=False, return_indices=True
    )
    code = encode(rgb[tuple(nearest)][None], book)[0]
    code[~alpha.reshape(H // 4, 4, W // 4, 4).any((1, 3))] = 0
    return code, np.packbits(alpha)


def build(atlas, anns, images, bank=BANK):
    import pyarrow.parquet as pq

    by_image = defaultdict(list)
    for rows in atlas["classes"].values():
        for r in rows:
            a = anns[r["annotation"]]
            assert r["image"] == a["image_id"] and not heldout(r["image"])
            by_image[r["image"]].append(a)
    book = np.load("run/book.npy")
    arrays = {}
    for path in sorted(Path("data").glob("coco*.parquet")):
        file = pq.ParquetFile(path)
        for batch in file.iter_batches(96, columns=["image_id", "image"]):
            for k, i in enumerate(batch.column("image_id").to_pylist()):
                if i not in by_image:
                    continue
                im = Image.open(
                    io.BytesIO(batch.column("image")[k].as_py()["bytes"])
                ).convert("RGB")
                assert im.size == (images[i]["width"], images[i]["height"]), i
                for a in by_image.pop(i):
                    code, bits = tokenize(im, a, book)
                    arrays["c" + str(a["id"])] = code
                    arrays["m" + str(a["id"])] = bits
        print(path, len(by_image), "photos remaining")
    if by_image:
        raise ValueError(f"Missing {len(by_image)} photos, e.g. {list(by_image)[:5]}")
    bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bank, **arrays)
    print("materialized", bank, bank.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    path = Path("data") / ZIP
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("unexpected COCO archive")
    with zipfile.ZipFile(path) as f:
        data = json.loads(f.read("annotations/instances_train2017.json"))
    images = {r["id"]: r for r in data["images"]}
    anns = {a["id"]: a for a in data["annotations"]}
    names = {c["id"]: c["name"] for c in data["categories"]}
    if args.materialize:
        atlas = json.loads(ATLAS.read_text())
    else:
        classes = select(anns, images, names)
        sources = {r["image"] for rows in classes.values() for r in rows}
        atlas = {
            "classes": classes,
            "archive_sha256": ARCHIVE,
            "licenses": data["licenses"],
            "sources": {i: images[i] for i in sorted(sources)},
        }
        ATLAS.write_text(json.dumps(atlas, indent=2) + "\n")
        print(
            "selected",
            sum(map(len, classes.values())),
            "regions from",
            len(sources),
            "sources",
        )
    if not args.index_only:
        build(atlas, anns, images)


if __name__ == "__main__":
    main()
