"""Learn class-conditioned shape and appearance distributions from the fitting split."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from codec import heldout
from fullscene.shapes import fit
from regions.fit import ARCHIVE, mask, quality
from regions.lvis import read_data
from regions.sources import ZIP
from scenery.discover import cluster, features, histogram, nearest
from scenery.discover import describe as tiles


def describe(samples):
    """Keep mean color and gain maps, mean spectra without phase and a pattern histogram."""
    colors = samples[..., :3].astype(float)
    luma = colors.mean(-1)
    # A cosine transform avoids wrapping the top onto the bottom of a subject.
    from scipy.fft import dctn

    brightness = dctn(luma - luma.mean(0), axes=(-2, -1), norm="ortho")
    amplitude = np.sqrt((brightness**2).mean(0))
    amplitude[0, 0] = 0
    hist = np.bincount(
        samples[..., 3].ravel(),
        weights=samples[..., 4].ravel().astype(float),
        minlength=256,
    )
    strongest = np.argsort(-hist, kind="stable")[:48]
    return {
        "color": np.rint(colors.mean(0) * 8).astype("uint8"),
        "gain": np.rint(samples[..., 4].mean(0) * 8).astype("uint8"),
        "power": np.clip(np.rint(32 * np.log1p(amplitude)), 0, 255).astype("uint8"),
        "ids": strongest.astype("uint8"),
        "freq": np.rint(255 * hist[strongest] / max(1, hist.max())).astype("uint8"),
    }


def pooled(groups):
    return {name: np.stack([group[name] for group in groups]) for name in groups[0]}


def aligned(row, photo, grid, side=16):
    # Fill outside the silhouette using the closest interior location.
    m = np.asarray(mask(row, side, side)) > 0
    if not m.any():
        m[:] = True
    y, x = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
    left, top, w, h = row["bbox"]
    u = ((left + (x + 0.5) * w / side) * 32 / photo["width"]).astype(int).clip(0, 31)
    v = ((top + (y + 0.5) * h / side) * 32 / photo["height"]).astype(int).clip(0, 31)
    return grid[v, u]


def learn(d, grids, spatial):
    photos = {p["id"]: p for p in d["images"] if p["id"] in grids}
    names = {c["id"]: c["name"] for c in d["categories"]}
    options = defaultdict(list)
    for row in d["annotations"]:
        k = row["image_id"]
        if k in photos and not row["iscrowd"] and row["segmentation"]:
            q = quality(row, photos[k])
            if q:
                options[names[row["category_id"]]].append((-q, row["id"], row))
    out = {}
    record = {}
    for label in sorted(names.values()):
        used = set()
        rows = []
        for _, _, row in sorted(options[label]):
            if row["image_id"] in used:
                continue
            used.add(row["image_id"])
            rows.append(row)
            if len(rows) == 150:
                break
        weights, labels, flips = fit(rows, return_labels=True)
        blocks = defaultdict(list)
        for r, j, flip in zip(rows, labels, flips, strict=True):
            if j < 0:
                continue
            k = r["image_id"]
            grid = aligned(r, photos[k], grids[k])
            blocks[j].append(grid[:, ::-1] if flip else grid)
        groups = [describe(np.stack(blocks[j])) for j in range(len(weights["counts"]))]
        weights.update(pooled(groups))
        record[label] = weights["counts"].tolist()
        out.update({label + "/" + k: v for k, v in weights.items()})
    # Cluster reduced layouts within each of the 24 previously discovered contexts.
    for j in range(24):
        a = np.stack([g for k, g in grids.items() if spatial[k] == j])
        x = a[..., :3].reshape(len(a), 4, 8, 4, 8, 3).mean((2, 4)).reshape(len(a), -1)
        labels = nearest(x, cluster(x, 6, 7300 + j))
        sets = [a[labels == i] for i in range(6) if (labels == i).sum() >= 8]
        weights = pooled([describe(group) for group in sets])
        weights["counts"] = np.array(list(map(len, sets)), np.uint16)
        name = f"context{j}"
        record[name] = weights["counts"].tolist()
        out.update({name + "/" + k: v for k, v in weights.items()})
    return out, record


def main():
    data = np.load("cache/scenery/samples.npz")
    context = dict(np.load("run/scene_contexts.npz"))
    ids = data["ids"]

    keep = ~heldout(ids)
    grids = dict(zip(ids[keep], data["grids"][keep], strict=True))
    groups = []
    book = np.load("run/book.npy")
    values = data["grids"][keep]
    for start in range(0, len(values), 256):
        x = features(tiles(values[start : start + 256], book), context, "bag")
        z = nearest(x, context["bag_tile"]).reshape(-1, 64)
        bag = np.hstack([histogram(z), histogram(z, spatial=True)])
        groups.extend(nearest(bag, context["spatial_scene"]))
    d = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    weights, counts = learn(d, grids, dict(zip(ids[keep], groups, strict=True)))
    np.savez_compressed("run/fullscene.npz", **weights)
    report = {"photos": len(grids), "counts": counts}
    Path("run/fullscene_fit.json").write_text(json.dumps(report, indent=1) + "\n")
    print(
        len(grids), len(weights), Path("run/fullscene.npz").stat().st_size, flush=True
    )


if __name__ == "__main__":
    main()
