"""Reduce a supervised instance outline and fitted connected colors into editable surfaces."""

import json
from pathlib import Path

import cv2
import numpy as np

from partfirst.photos.regions import perimeter
from tabby.program import design

from .build import LIBRARY
from .select import CACHE, SIZE, eligible, get

PICKS = json.loads(Path(__file__).with_name("picks.json").read_bytes())


def regions(rgb, mask, limit=20):
    """Use the photo experiment's LAB grouping with a relative size floor for small instances."""
    inner = cv2.erode(mask, np.ones((3, 3), "u1"))
    if inner.sum() < 0.52 * mask.sum():
        inner = mask
    lab = cv2.cvtColor(cv2.bilateralFilter(rgb, 5, 28, 2), cv2.COLOR_RGB2LAB)
    pixels = lab[inner > 0].astype("f")
    cv2.setRNGSeed(17)
    k = min(7, len(pixels))
    _, ids, _ = cv2.kmeans(pixels, k, None, (3, 16, 0.1), 2, cv2.KMEANS_PP_CENTERS)
    labels = np.zeros_like(mask)
    labels[inner > 0] = ids.ravel() + 1
    mean = rgb[inner > 0].mean(0)
    pool = []
    for cls in range(1, k + 1):
        n, parts, boxes, _ = cv2.connectedComponentsWithStats(
            (labels == cls).astype("u1")
        )
        for j in range(1, n):
            size = boxes[j, 4]
            if size < max(5, mask.sum() * 0.001):
                continue
            region = parts == j
            contrast = np.linalg.norm(rgb[region].mean(0) - mean)
            pts = perimeter(region.astype("u1"), max(0.55, 0.006 * np.sqrt(mask.sum())))
            if pts:
                xy = np.asarray(pts) + 0.5
                if cv2.contourArea(xy.astype("f")) < 1:
                    continue
                weight = size**0.66 * (contrast + 20)
                pool.append((weight, cv2.contourArea(xy.astype("f")), xy, region))
    chosen = sorted(pool, key=lambda row: -row[0])[:limit]
    return [
        (xy, region) for _, _, xy, region in sorted(chosen, key=lambda row: -row[1])
    ]


def scene(row):
    polys, rgb, mask = get(row)
    unit = 256 / SIZE

    def group(parent, pts):
        return {
            "parent": parent,
            "pivot": ((pts.min(0) + pts.max(0)) * unit * 0.5).round(1).tolist(),
            "shift": [0, 0],
            "turn_deg": 0,
            "scale": 1,
        }

    groups = {
        "world": {"pivot": [128, 128]},
        "subject": group("world", np.vstack(polys)),
    }
    surfaces = {}

    def paint(key, parent, pts, keep):
        obj = {
            "parent": parent,
            "depth": len(surfaces) + 1,
            "outline": (pts * unit).round(1).ravel().tolist(),
            "tilt": True,
        }
        xy = (np.argwhere(keep)[:, ::-1] + 0.5) * unit
        cols = design(obj, xy)
        x = np.column_stack(list(cols.values()))
        # Estimate Tabby's local linear light field with weak regularization on the slopes.
        beta = np.linalg.solve(x.T @ x + np.diag([0, 2, 2]), x.T @ rgb[keep])
        obj["tone"] = {
            name: v.round().astype(int).tolist() for name, v in zip(cols, beta)
        }
        surfaces[key] = obj

    for i, p in enumerate(polys):
        shape = cv2.approxPolyDP(p.astype("f"), 0.4, True).reshape(-1, 2).astype(float)
        if len(shape) >= 3:
            paint(f"body_{i + 1}", "subject", shape, mask > 0)
    for i, (pts, keep) in enumerate(regions(rgb, mask)):
        key = f"region_{i + 1}"
        groups[key] = group("subject", pts)
        paint(key, key, pts, keep)
    return {"units": "px at 256 square", "groups": groups, "surfaces": surfaces}


def fit():
    ledger = json.loads((CACHE / "ledger.json").read_bytes())
    ids = eligible()
    data = {}
    for key, choice in PICKS.items():
        label = key.replace("_", " ")
        row = next(r for r in ledger[label] if r["ann"] == choice["ann"])
        uid, ann = row["uid"], row["ann"]
        assert uid == choice["uid"] and uid in ids
        source = f"COCO train2017 image {uid}, annotation {ann}, supplied polygon and fitted RGB regions"
        data[key] = {
            "source": source,
            "aliases": choice["aliases"],
            "scene": scene(row),
        }
    return data


if __name__ == "__main__":
    data = fit()
    LIBRARY.parent.mkdir(exist_ok=True, parents=True)
    LIBRARY.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(len(data), LIBRARY.stat().st_size)
