"""Evaluate whether short edits select human-recognizable regions. Never train on masks."""

import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from branches.affinity import PATH
from branches.baseline import fixed, ward
from branches.budget import optimal
from branches.coordinates import Coordinates
from branches.tree import at_area, group, index, select
from codec import heldout
from regions.fit import ARCHIVE
from regions.lvis import read_data
from regions.sources import ZIP

KINDS = ("fixed", "ward", "color", "full")
BUDGETS = (1, 2, 4, 8)


def masks(ids):
    data = read_data(ZIP, ARCHIVE, "annotations/instances_train2017.json")
    names = {r["id"]: r["name"] for r in data["categories"]}
    photos = {r["id"]: r for r in data["images"] if r["id"] in ids}
    candidates = defaultdict(list)
    for r in data["annotations"]:
        if r["image_id"] in photos and not r["iscrowd"]:
            candidates[r["image_id"]].append(r)
    for i, photo in photos.items():
        for a in sorted(candidates[i], key=lambda r: -r["area"]):
            m = Image.new("1", (128, 128))
            d = ImageDraw.Draw(m)
            for poly in a["segmentation"]:
                xy = (
                    np.asarray(poly).reshape(-1, 2)
                    * 128
                    / [photo["width"], photo["height"]]
                )
                d.polygon(xy.ravel().tolist(), fill=1)
            pixels = np.asarray(m)
            cells = pixels.reshape(32, 4, 32, 4).sum((1, 3)) >= 8
            if not 0.04 <= cells.mean() <= 0.65:
                continue
            yield i, (a["id"], names[a["category_id"]], pixels, cells)
            break


def quality(selected, target):
    px = selected.reshape(32, 32).repeat(4, 0).repeat(4, 1)
    tp = (px & target).sum()
    spill = (px & ~target).sum()
    return [
        round(float(v), 6)
        for v in (
            tp / (target.sum() + spill),
            tp / target.sum(),
            spill / max(px.sum(), 1),
        )
    ]


def load():
    global params, book
    params = dict(np.load(PATH))
    book = np.load("run/book.npy")


def evaluate(job):
    i, grid, (annotation, name, pixels, cells) = job
    click = int(distance_transform_edt(np.pad(cells, 1))[1:-1, 1:-1].argmax())
    row = {
        "image": int(i),
        "annotation": annotation,
        "name": name,
        "area": int(cells.sum()),
        "click": click,
    }
    row["grid"] = quality(cells, pixels)
    raw_id = grid[..., 3]
    row["same_id"] = quality(raw_id == raw_id.flat[click], pixels)
    for mode in KINDS:
        if mode == "fixed":
            children = fixed(grid)
        elif mode == "ward":
            children = ward(grid)
        else:
            children = group(grid, book, params, mode)
        parents, size = index(children)
        chosen = at_area(parents, size, click, 64)
        hint = at_area(parents, size, click, int(cells.sum()))
        best = optimal(children, cells, k=max(BUDGETS))
        result = {}
        for key, nodes in [("point", [chosen]), ("size", [hint])] + [
            (str(k), best[k - 1]) for k in BUDGETS
        ]:
            result[key] = [nodes, *quality(select(children, nodes), pixels)]
        row[mode] = result
        if mode == "full":
            c = Coordinates(grid, children)
            assert np.array_equal(grid, c.decode())
            delta = [6, -4, 8]
            region = select(children, [chosen]).reshape(32, 32)
            q = c.shift(chosen, delta)
            target = grid.copy()
            target[region, :3] = np.clip(grid[region, :3].astype(int) + delta, 0, 31)
            assert np.array_equal(q.decode(), target)
            assert np.array_equal(q.shift(chosen, np.negative(delta)).decode(), grid)
    return row


def summarize(rows):
    stats = {"n": len(rows)}
    for key in ["grid", "same_id"]:
        stats[key] = np.mean([r[key] for r in rows], axis=0).tolist()
    for mode in KINDS:
        stats[mode] = {}
        for name in rows[0][mode]:
            vals = [r[mode][name][1:] for r in rows]
            stats[mode][name] = np.mean(vals, axis=0).tolist()
    rng = np.random.default_rng(4908)
    stats["full_minus"] = {}
    for mode in KINDS[:-1]:
        stats["full_minus"][mode] = {}
        for name in rows[0][mode]:
            a = np.array([r["full"][name][1] - r[mode][name][1] for r in rows])
            interval = np.percentile(
                rng.choice(a, (2000, len(rows))).mean(1), [2.5, 97.5]
            )
            stats["full_minus"][mode][name] = [
                float(a.mean()),
                *interval.tolist(),
                int((a > 0).sum()),
                int((a < 0).sum()),
            ]
    return stats


def main():
    data = np.load("cache/scenery/samples.npz")
    keep = heldout(data["ids"])
    ids = data["ids"][keep]
    grids = data["grids"][keep]
    targets = dict(masks(set(ids.tolist())))
    print("eligible", len(targets), flush=True)
    jobs = [(i, g, targets[i]) for i, g in zip(ids, grids) if i in targets]
    rows = []
    with Pool(6, initializer=load) as pool:
        for k, row in enumerate(pool.imap(evaluate, jobs, chunksize=6)):
            rows.append(row)
            if k % 120 == 0:
                print(k, flush=True)
    stats = summarize(rows)
    with Path("run/branch_trials.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=f)
    Path("run/branch_study.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()
