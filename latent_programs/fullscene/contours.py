"""Development diagnostic on separate COCO IDs. Measure silhouette detail, not realism."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from codec import heldout
from fullscene.model import Generator
from fullscene.shapes import sample
from regions.fit import ARCHIVE, mask, quality
from regions.lvis import read_data
from regions.sources import ZIP


def stats(m):
    # Long side = 96 in both groups. Pad before counting transitions on the exterior.
    box = Image.fromarray(np.asarray(m).astype("uint8") * 255)
    box = box.crop(box.getbbox())
    size = tuple(max(1, round(96 * n / max(box.size))) for n in box.size)
    a = np.array(box.resize(size, Image.Resampling.BILINEAR)) >= 100
    padded = np.pad(a, 4)
    perimeter = sum(np.count_nonzero(np.diff(padded, axis=j)) for j in range(2))
    y, x = np.mgrid[-3:4, -3:4]
    opened = ndi.binary_opening(padded, x * x + y * y <= 9)
    return [
        float(perimeter / np.sqrt(a.sum())),
        float(1 - opened.sum() / a.sum()),
        float(a.mean()),
    ]


def main():
    d = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    photos = {
        r["id"]: r
        for r in d["images"]
        if heldout(r["id"]) and r["license"] in (4, 7, 9, 10)
    }
    names = {r["id"]: r["name"] for r in d["categories"]}
    groups = defaultdict(list)
    for r in d["annotations"]:
        k = r["image_id"]
        if k in photos and not r["iscrowd"] and r["segmentation"]:
            q = quality(r, photos[k])
            if q:
                groups[names[r["category_id"]]].append((-q, r["id"], r))
    g = Generator()
    records = {}
    for name in g.classes:
        refs = []
        used = set()
        for _, _, r in sorted(groups[name]):
            if r["image_id"] in used:
                continue
            used.add(r["image_id"])
            w, h = r["bbox"][2:]
            dims = [max(1, round(128 * n / max(w, h))) for n in (w, h)]
            a = np.asarray(mask(r, *dims)) > 0
            if a.any():
                refs.append([r["id"], *stats(a)])
            if len(refs) == 40:
                break
        draws = [[s, *stats(sample(g.weights[name], s)[0])] for s in range(40)]
        if refs:
            records[name] = {"reference": refs, "sample": draws}
    summary = {
        k: np.mean(
            [np.mean(np.array(v[k])[:, 1:], axis=0) for v in records.values()], axis=0
        ).tolist()
        for k in ("reference", "sample")
    }
    result = {
        "columns": [
            "annotation_or_seed",
            "normalized_perimeter",
            "thin_fraction",
            "fill",
        ],
        "classes": len(records),
        "reference_n": sum(len(v["reference"]) for v in records.values()),
        "summary": summary,
        "rows": records,
    }
    Path("run/fullscene_contours.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(result["classes"], result["reference_n"], summary)


if __name__ == "__main__":
    main()
