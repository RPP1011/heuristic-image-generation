"""Evaluate a single source click and translated part after an unknown rotation."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .bench import cohort
from .fetch import ROOT
from .local import FILE, Local
from .local_study import compare
from .persist import observe
from .pose_transfer import iou
from .range_study import overlap, rendered
from .rgb_hull import photographs, recover
from .rotate_data import split
from .rotor import angle

REPORT = Path("run/assembly_persist.json")


def objects(confirm):
    if not confirm:
        return cohort("val", 24)
    group = cohort("test", 1152)[1024:]
    earlier = json.loads(Path("run/assembly_range.json").read_text())["cases"]
    assert len(group) == 128 and min(i for i, _ in group) > max(
        r["id"] for r in earlier
    )
    return group


def questions(src, ref, a, b, components=True):
    """Evaluate on external annotation, never returned to the observation code."""
    n = len(src)
    labels = np.r_[a, b]
    if components:
        p, q = cKDTree(np.vstack((src, ref))).query_pairs(0.12, output_type="ndarray").T
        keep = labels[p] == labels[q]
        graph = csr_matrix(
            (np.ones(keep.sum()), (p[keep], q[keep])), shape=(len(labels),) * 2
        )
        groups = connected_components(graph, directed=False)[1]
    else:
        groups = labels
    tests = []
    for g in np.unique(groups):
        indices = np.flatnonzero(groups[:n] == g)
        mask = groups[n:] == g
        if len(indices) < 16 or mask.sum() < 20:
            continue
        region = src[indices]
        click = int(indices[np.linalg.norm(region - region.mean(0), axis=1).argmin()])
        tests.append((int(a[click]), click, mask))
    counts = Counter(t[0] for t in tests)
    return sorted(tests, key=lambda t: (counts[t[0]] < 2, -t[2].sum())), any(
        c > 1 for c in counts.values()
    )


def inputs(t, p, mode):
    if mode == "depth":
        return t.a, t.b
    if mode != "rgb":
        raise ValueError("invalid observation modality")
    unseen = np.setdiff1d(np.arange(len(p)), np.r_[t.source_ids, t.reference_ids])
    return recover(photographs(p[t.source_ids])), recover(
        photographs(p[unseen] @ t.rotation)
    )


def selections(outputs, bands, index):
    src, ids = outputs["replay"]
    methods = {
        k: (p, g == (bands if k == "height" else ids)[index])
        for k, (p, g) in outputs.items()
    }
    p, mask = methods["refresh"]
    nearby = np.zeros(len(p), bool)
    nearby[
        np.argsort(np.linalg.norm(p - src[index], axis=1), kind="stable")[: mask.sum()]
    ] = True
    methods["nearby"] = (p, nearby)
    return methods


def consistency(src, target):
    return float(np.mean([iou(src == k, target == k) for k in np.union1d(src, target)]))


def shift(xyz, mask, dx, r):
    moved = xyz.copy()
    moved[mask, 0] += dx
    return moved @ r


def assess(i, p, seg, model, mode):
    t = split(i, p)
    a, b = inputs(t, p, mode)
    outputs, bands, pose, trace = observe(model, a, b)
    # Only evaluation and the simulated edit command below have access to labels.
    src, ref = p[t.source_ids], p[t.reference_ids]
    args = src, ref, seg[t.source_ids], seg[t.reference_ids]
    queries, multiple = questions(*args)
    full, _ = questions(*args, components=False)
    base, groups = outputs["replay"]
    tree = cKDTree(base)
    source = groups[tree.query(ref)[1]]
    probe = ref @ t.rotation @ pose.T
    lookups = {k: cKDTree(x).query(probe)[1] for k, (x, g) in outputs.items()}
    lookups["nearby"] = lookups["refresh"]
    repeat = {
        k: consistency(source, g[lookups[k]])
        for k, (x, g) in outputs.items()
        if k != "height"
    }

    def clicks(qq):
        rows = []
        for label, j, truth in qq:
            snap = int(tree.query(src[j])[1])
            methods = selections(outputs, bands, snap)
            scores = {
                k: iou(mask[lookups[k]], truth) for k, (_, mask) in methods.items()
            }
            rows.append(
                {
                    "label": label,
                    "sample": j,
                    "source": int(groups[snap]),
                    "snap": snap,
                    "size": int(truth.sum()),
                    "scores": scores,
                }
            )
        return rows

    trials = clicks(queries)
    semantic = clicks(full)
    results = {
        "id": i,
        "sizes": [len(a), len(b)],
        "angle": angle(t.rotation, pose),
        "codes": trace,
        "multiple": multiple,
        "repeat": repeat,
        "components": trials,
        "semantic": semantic,
        "views": {},
    }
    if not trials:
        return results
    _, j, mask = queries[0]
    dx = 0.125 if src[j, 0] < 0 else -0.125
    results["shift_steps"] = int(dx * 32)
    truth, orange = rendered(shift(ref, mask, dx, t.rotation), mask)
    for k, (xyz, sel) in selections(outputs, bands, trials[0]["snap"]).items():
        fg, paint = rendered(shift(xyz, sel, dx, pose), sel)
        results["views"][k] = {
            "iou": overlap(fg, truth),
            "paint": overlap(paint, orange),
            "count": int(sel.sum()),
        }
    return results


def trial(job):
    i, p, split_name, mode = job
    with h5py.File(ROOT / (split_name + "0.h5")) as f:
        seg = f["seg"][i]
    with np.load(FILE) as w:
        model = Local(w)
    return assess(i, p, seg, model, mode)


def summary(rows):
    table = {}

    def collect(key, items):
        if items:
            table[key] = compare(
                {k: [r[k] for r in items] for k in items[0]}, "refresh"
            )

    collect("repeat", [r["repeat"] for r in rows])
    for name in ("components", "semantic"):
        collect(
            name,
            [
                {
                    k: float(np.mean([q["scores"][k] for q in r[name]]))
                    for k in r[name][0]["scores"]
                }
                for r in rows
                if r[name]
            ],
        )
    for name in ["iou", "paint"]:
        for suffix in ["", "_multiple"]:
            collect(
                name + suffix,
                [
                    {k: float(np.mean(v[name])) for k, v in r["views"].items()}
                    for r in rows
                    if r["views"] and (not suffix or r["multiple"])
                ],
            )
    info = {
        "eligible": sum(bool(r["components"]) for r in rows),
        "semantic": sum(bool(r["semantic"]) for r in rows),
        "multiple": sum(r["multiple"] for r in rows),
        "clicks": sum(len(r["components"]) for r in rows),
        "fallback": sum(r["codes"]["update"]["counts"].count(0) for r in rows),
        "within15": sum(r["angle"] <= 15 for r in rows),
        "over90": sum(r["angle"] > 90 for r in rows),
    }
    return {"counts": info, "summary": table, "cases": rows}


def main(confirm):
    data = objects(confirm)
    out = {}
    for mode in ("depth", "rgb"):
        jobs = [(i, p, "test" if confirm else "val", mode) for i, p in data]
        rows = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for result in pool.map(trial, jobs):
                rows.append(result)
                if len(rows) % 16 == 0:
                    print(mode, len(rows), flush=True)
        out[mode] = summary(rows)
        print(mode, out[mode]["counts"], flush=True)
        for k, v in out[mode]["summary"].items():
            print(k, {m: round(x["mean"], 4) for m, x in v.items()}, flush=True)
        (ROOT / f"persist_{mode}.json").write_text(
            json.dumps(out[mode], allow_nan=False)
        )
    path = REPORT if confirm else ROOT / "persist_val.json"
    path.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true")
    main(parser.parse_args().confirm)
