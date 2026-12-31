"""Fit an independent LVIS train dictionary using COCO train photos only."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from codec import heldout
from fetch import fetch
from regions.fit import ARCHIVE, build, modes, quality
from regions.sources import ZIP

LVIS = "lvis_v1_train.json.zip"
URL = "https://dl.fbaipublicfiles.com/LVIS/" + LVIS
SHA = "334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba"
INDEX = Path("run/lvis_atlas.json")
BANK = Path("cache/regions/lvis.npz")


def read_data(name, digest, member):
    path = Path("data") / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    with zipfile.ZipFile(path) as f:
        return json.loads(f.read(member))


def eligible(coco, lvis):
    """Require matching train ID, split and image dimensions, then filter rights."""
    matched = {}
    for row in lvis:
        id_ = row["id"]
        if id_ not in coco or "/train2017/" not in row["coco_url"]:
            continue
        src = coco[id_]
        if Path(row["coco_url"]).name != src["file_name"] or any(
            src[k] != row[k] for k in ("height", "width")
        ):
            raise ValueError(f"Inconsistent photo {id_}")
        if src["license"] in (4, 7, 9, 10):
            matched[id_] = src
    ids = np.array(sorted(matched), dtype=np.int64)
    return {int(i): matched[i] for i in ids[~heldout(ids)]}


def shard_ids():
    import pyarrow.parquet as pq

    photos = set()
    for index in range(40):
        column = pq.read_table(f"data/coco{index:02d}.parquet", columns=["image_id"])[
            "image_id"
        ]
        photos.update(column.to_pylist())
    return photos


def fit(data, coco, available):
    candidates = eligible(coco, data["images"])
    photos = {i: src for i, src in candidates.items() if i in available}
    choices = defaultdict(list)
    for a in data["annotations"]:
        im = photos.get(a["image_id"])
        if (
            im
            and not a.get("iscrowd", False)
            and isinstance(a["segmentation"], list)
            and a["segmentation"]
        ):
            q = quality(a, im)
            if q > 0:
                choices[a["category_id"]].append((q, a))
    classes = {}
    support = {}
    for c in sorted(data["categories"], key=lambda c: c["id"]):
        options = choices[c["id"]]
        distinct = len({a["image_id"] for _, a in options})
        key = c["name"]
        support[key] = {k: c[k] for k in ("id", "synset", "frequency", "synonyms")}
        support[key].update(photos=distinct, instances=len(options))
        # Avoid single-example classes. Retain sparse classes with explicit support.
        if distinct >= 2:
            classes[key] = modes(options)
    selected = {r["image"] for rows in classes.values() for r in rows}
    stats = {
        "before_shard_join": len(candidates),
        "shard_ids": len(available),
        "eligible_images": len(photos),
        "instances": sum(len(v) for v in choices.values()),
        "classes": len(classes),
        "modes": sum(len(v) for v in classes.values()),
        "selected_images": len(selected),
        "licenses": dict(Counter(coco[i]["license"] for i in sorted(selected))),
        "tiers": {},
    }
    for tier in ("f", "c", "r"):
        keys = [k for k, v in support.items() if v["frequency"] == tier]
        stats["tiers"][tier] = {
            "total": len(keys),
            "retained": sum(k in classes for k in keys),
            "at_least_eight_photos": sum(support[k]["photos"] >= 8 for k in keys),
        }
    return {
        "classes": classes,
        "support": support,
        "stats": stats,
        "coco_sha256": ARCHIVE,
        "lvis_sha256": SHA,
        "sources": {
            i: {k: coco[i][k] for k in ("license", "flickr_url", "file_name")}
            for i in sorted(selected)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    Path("data").mkdir(exist_ok=True)
    fetch((LVIS, URL))
    fetch((ZIP, "https://s3.amazonaws.com/images.cocodataset.org/annotations/" + ZIP))
    coco = {
        i["id"]: i
        for i in read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")[
            "images"
        ]
    }
    data = read_data(LVIS, SHA, "lvis_v1_train.json")
    print(
        "training annotations", len(data["annotations"]), "images", len(data["images"])
    )
    if args.materialize:
        atlas = json.loads(INDEX.read_text())
        if atlas["coco_sha256"] != ARCHIVE or atlas["lvis_sha256"] != SHA:
            raise ValueError("wrong annotation revision")
    else:
        atlas = fit(data, coco, shard_ids())
        INDEX.write_text(json.dumps(atlas, separators=(",", ":")) + "\n")
    print(atlas["stats"])
    if not args.index_only:
        build(atlas, {a["id"]: a for a in data["annotations"]}, coco, bank=BANK)


if __name__ == "__main__":
    main()
