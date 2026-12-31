"""Fit a second atlas without consulting any development or test inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from clarity.isolation import score
from codec import heldout
from regions.fit import ARCHIVE, ATLAS, BANK, build, modes, quality
from regions.lvis import read_data, shard_ids
from regions.sources import ZIP

INDEX = Path("run/isolated_atlas.json")
PRIVATE = Path("cache/clarity/isolated.npz")
REPORT = Path("run/isolation.json")


def fit(data, available):
    images = {r["id"]: r for r in data["images"]}
    anns = {a["id"]: a for a in data["annotations"]}
    names = {r["id"]: r["name"] for r in data["categories"]}
    ids = np.array(sorted(images))
    valid = {
        int(i)
        for i in ids[~heldout(ids)]
        if i in available and images[i]["license"] in (4, 7, 9, 10)
    }
    grouped = defaultdict(list)
    for a in anns.values():
        if a["image_id"] in valid:
            grouped[a["image_id"]].append(a)
    candidates = defaultdict(list)
    for i, group in grouped.items():
        for a in group:
            if a["iscrowd"] or not a["segmentation"] or not quality(a, images[i]):
                continue
            q, _ = score(a, images[i], group)
            if q > 0:
                candidates[names[a["category_id"]]].append((q, a))
    assert set(candidates) == set(names.values())
    choices = {k: modes(options) for k, options in sorted(candidates.items())}
    assert all(choices.values())
    sources = sorted({r["image"] for rows in choices.values() for r in rows})
    clean = {
        "classes": choices,
        "archive_sha256": ARCHIVE,
        "licenses": data["licenses"],
        "sources": {i: images[i] for i in sources},
    }

    def audit(classes):
        rows = []
        for name, items in classes.items():
            for r in items:
                i = r["image"]
                a = anns[r["annotation"]]
                q, d = score(a, images[i], grouped[i])
                rows.append(
                    {
                        "label": name,
                        "id": a["id"],
                        "image": i,
                        "isolated_quality": round(q, 6),
                        "clipped": d["clipped"],
                        "pieces": d["pieces"],
                        "overlap": round(d["overlap"], 6),
                        "area": a["area"],
                    }
                )
        return rows

    original = json.loads(ATLAS.read_text())["classes"]
    audit_doc = {
        "available_images": len(available),
        "eligible_photos": len(valid),
        "candidates": sum(map(len, candidates.values())),
        "original": audit(original),
        "isolated": audit(choices),
    }
    return clean, audit_doc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    data = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    if not args.materialize:
        clean, audit = fit(data, shard_ids())
        INDEX.write_text(json.dumps(clean, indent=2) + "\n")
        REPORT.write_text(json.dumps(audit, separators=(",", ":")) + "\n")
        print("fit", audit["candidates"], len(audit["isolated"]), flush=True)
    else:
        clean = json.loads(INDEX.read_text())
    images = {r["id"]: r for r in data["images"]}
    anns = {a["id"]: a for a in data["annotations"]}
    atlases = [("new", clean, PRIVATE)]
    if args.original:
        atlases.append(("original", json.loads(ATLAS.read_text()), BANK))
    # Decode source bytes once for the union. Separate the archives afterwards.
    merged = {
        r["annotation"]: r
        for _, atlas, _ in atlases
        for rows in atlas["classes"].values()
        for r in rows
    }
    combined = PRIVATE.with_name("combined.npz")
    build({"classes": {"union": list(merged.values())}}, anns, images, combined)
    with np.load(combined) as z:
        arrays = dict(z)
    for name, atlas, dest in atlases:
        keys = [
            prefix + str(r["annotation"])
            for rows in atlas["classes"].values()
            for r in rows
            for prefix in "cm"
        ]
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **{k: arrays[k] for k in keys})
        print(name, dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
