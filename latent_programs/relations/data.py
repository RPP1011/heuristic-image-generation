"""Derive weakly grounded links from COCO train, retaining only unambiguous instances."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from codec import heldout
from regions.fit import ARCHIVE
from regions.lvis import read_data
from regions.sources import ZIP
from relations.phrases import Reader

ROOT = Path("cache/relations")


def reserve(a, b):
    pair = "|".join(sorted((a, b)))
    return (
        int.from_bytes(
            hashlib.sha256(("roles-v1:" + pair).encode()).digest()[:4], "little"
        )
        % 5
        == 0
    )


def vector(a, b):
    x, y, w, h = a
    u, v, s, t = b
    scale = (max(w, h) + max(s, t)) / 2
    return [
        abs(x + w / 2 - u - s / 2) / scale,
        (y + h / 2 - v - t / 2) / scale,
        math.log(max(w, h) / max(s, t)),
    ]


def unique(instances, width, height):
    labels = defaultdict(list)
    for r in instances:
        labels[r["category_id"]].append(r)
    result = {}
    for label, rows in labels.items():
        if len(rows) != 1:
            continue
        r = rows[0]
        if r["iscrowd"] or r["area"] < 0.003 * width * height or min(r["bbox"][2:]) < 8:
            continue
        result[label] = r["bbox"]
    return result


def main():
    raw = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    names = {r["id"]: r["name"] for r in raw["categories"]}
    reader = Reader(sorted(names.values()))
    inst = defaultdict(list)
    for r in raw["annotations"]:
        inst[r["image_id"]].append(r)
    boxes = {}
    for r in raw["images"]:
        k = r["id"]
        selected = unique(inst[k], r["width"], r["height"])
        if len(selected) >= 2:
            boxes[k] = {names[j]: b for j, b in selected.items()}
    del raw, inst
    print(len(boxes), "photos with multiple unique classes", flush=True)
    captions = read_data(ZIP, ARCHIVE, "annotations/captions_train2017.json")[
        "annotations"
    ]
    rows = []
    for cap in sorted(captions, key=lambda r: r["id"]):
        image = cap["image_id"]
        if image not in boxes:
            continue
        objs, edges = reader.read(cap["caption"])
        known = boxes[image]
        for edge in edges:
            a, b = objs[edge["i"]], objs[edge["j"]]
            if a == b or a not in known or b not in known:
                continue
            test = bool(heldout(image))
            unseen = reserve(a, b)
            if unseen and not test:
                continue
            rows.append(
                {
                    "image": image,
                    "caption": cap["id"],
                    "a": a,
                    "b": b,
                    "bridge": edge["bridge"],
                    "hard": edge["hard"],
                    "target": vector(known[a], known[b]),
                    "split": ("novel" if unseen else "ordinary") if test else "fit",
                }
            )
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "links.json").write_text(json.dumps(rows))
    for split in ("fit", "ordinary", "novel"):
        data = [r for r in rows if r["split"] == split]
        print(
            split,
            len(data),
            len({r["image"] for r in data}),
            len({tuple(sorted([r["a"], r["b"]])) for r in data}),
            flush=True,
        )


if __name__ == "__main__":
    main()
