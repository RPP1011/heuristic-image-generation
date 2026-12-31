"""Does a visual motif mean different things in different surroundings?"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from codec import heldout
from regions.fit import ARCHIVE
from regions.lvis import read_data
from regions.sources import ZIP
from scenery.discover import BOOK, histogram, nearest
from scenery.extract import ROOT
from scenery.probe import paired

INDEX = 36


def surroundings(motifs, centers):
    """Exclude tile (4,4) from the bag AND the corresponding quadrant."""

    def pool(spatial):
        clean = motifs.copy()
        clean[:, INDEX] = 48
        values = histogram(clean, k=49, spatial=spatial).reshape(len(clean), -1, 49)
        return values[:, :, :48].reshape(len(clean), -1) * np.sqrt(64 / 63)

    return nearest(np.hstack([pool(False), pool(True)]), centers)


def foreground(photos):
    """Use labeled foreground only for interpretation after visual discovery."""
    d = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    names = {r["id"]: r["name"] for r in d["categories"]}
    meta = {r["id"]: r for r in d["images"]}
    found = defaultdict(set)
    for a in d["annotations"]:
        i = a["image_id"]
        if i not in photos or a["iscrowd"]:
            continue
        im = meta[i]
        x = int(im["width"] * 4.5 / 8)
        y = int(im["height"] * 4.5 / 8)
        u, v, w, h = a["bbox"]
        if not (u - 1 <= x <= u + w + 1 and v - 1 <= y <= v + h + 1):
            continue
        plane = Image.new("1", (im["width"], im["height"]))
        pen = ImageDraw.Draw(plane)
        for poly in a["segmentation"]:
            pen.polygon(poly, fill=1)
        if plane.getpixel((x, y)):
            found[i].add(names[a["category_id"]])
    return sorted(names.values()), {
        i: next(iter(v)) for i, v in found.items() if len(v) == 1
    }


def conditional(m, c, y, train, n):
    counts = np.zeros((48, 24, n))
    np.add.at(counts, (m[train], c[train], y[train]), 1)
    prior = counts.sum((0, 1)) + 1
    prior /= prior.sum()

    def normalize(v):
        return v / v.sum(-1, keepdims=True)

    by_m = normalize(counts.sum(1) + 10 * prior)
    by_c = normalize(counts.sum(0) + 10 * prior)
    combined = normalize(counts + 10 * (by_m[:, None] + by_c[None]))
    return counts, by_m, by_c, combined


def main():
    a = dict(np.load(ROOT / "assignments.npz"))
    names, known = foreground(set(a["ids"].tolist()))
    with np.load(BOOK) as weights:
        groups = surroundings(a["motifs"], weights["spatial_scene"])
    keep = np.isin(a["ids"], list(known))
    ids = a["ids"][keep]
    m = a["motifs"][keep, INDEX]
    c = groups[keep]
    y = np.array([names.index(known[k]) for k in ids])
    test = heldout(ids)
    counts, by_m, by_c, combined = conditional(m, c, y, ~test, len(names))
    rows = {}
    loss = {}
    test_m, test_c = m[test], c[test]
    base = counts.sum((0, 1)) + 1
    independent = by_m[test_m] * by_c[test_c] / base
    independent /= independent.sum(1, keepdims=True)
    for name, probs in [
        ("motif", by_m[test_m]),
        ("surround", by_c[test_c]),
        ("mixture", (by_m[test_m] + by_c[test_c]) / 2),
        ("product", independent),
        ("both", combined[test_m, test_c]),
    ]:
        loss[name] = -np.log2(probs[np.arange(test.sum()), y[test]])
        rows[name] = {
            "hits": int((probs.argmax(1) == y[test]).sum()),
            "bits": float(loss[name].mean()),
        }
    groups_used = []
    for i in range(48):
        for j in range(24):
            n = int(counts[i, j].sum())
            if n < 15:
                continue
            best = int(counts[i, j].argmax())
            chosen = test & (m == i) & (c == j)
            groups_used.append(
                {
                    "motif": i,
                    "context": j,
                    "train_n": n,
                    "word": names[best],
                    "train_hits": int(counts[i, j, best]),
                    "test_n": int(chosen.sum()),
                    "test_hits": int((chosen & (y == best)).sum()),
                }
            )
    summary = {
        "train": int((~test).sum()),
        "test": int(test.sum()),
        "readouts": rows,
        "gain_over_mixture": paired(loss["mixture"] - loss["both"]),
        "gain_over_product": paired(loss["product"] - loss["both"]),
        "gain_over_motif": paired(loss["motif"] - loss["both"]),
        "gain_over_surround": paired(loss["surround"] - loss["both"]),
    }
    print(summary, flush=True)
    summary["groups"] = groups_used
    summary["heldout"] = [
        [
            int(i),
            int(t),
            int(k),
            names[l],
            names[by_m[t].argmax()],
            names[by_c[k].argmax()],
            names[combined[t, k].argmax()],
        ]
        for i, t, k, l in zip(ids[test], m[test], c[test], y[test])
    ]
    Path("run/shared_motifs.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
