"""One-way observation boundary. Only two silhouettes enter program inference."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from . import edits, render
from .fetch import ROOT
from .observe import fields, masks, signature
from .program import WEIGHTS, Linear, Vocabulary, hull, pack, points


def cohort(split, n):
    def keys(s):
        return [
            Path(path).stem
            for path in json.loads((ROOT / f"{s}0_id2file.json").read_text())
        ]

    used = set(keys("train"))
    if split == "test":
        used.update(keys("val"))
    ids = []
    for i, name in enumerate(keys(split)):
        if name not in used:
            ids.append(i)
            used.add(name)
    with h5py.File(ROOT / f"{split}0.h5") as f:
        return [(i, f["data"][i]) for i in ids[:n]]


def proposals(pair, models, training, keys):
    closest = int((keys @ signature(pair)).argmax())
    out = {"hull": hull(pair), "example": fields(training[closest])}
    trace = {"closest_silhouette": closest}
    for name, model in models.items():
        if name == "linear":
            q = model.encode(pair)
            info = {}
        else:
            q, info = model.encode(pair)
            out[name + "_init"] = model.decode(np.array(info["start"]))
        out[name] = model.decode(q)
        trace[name] = {"hex": pack(q).hex(), **info}
    return out, trace


def shape(ref, pred):
    a = cKDTree(ref).query(pred)[0]
    b = cKDTree(pred).query(ref)[0]
    p, r = (a <= 0.08).mean(), (b <= 0.08).mean()
    return {
        "distance": float((a.mean() + b.mean()) / 2),
        "f1": float(2 * p * r / max(1e-9, p + r)),
    }


def evaluate(row):
    split, i, ref, result, trace, groups = row
    with h5py.File(ROOT / f"{split}0.h5") as f:
        labels = f["seg"][i]
        category = int(f["label"][i, 0])
    views = [render.view(ref, j) for j in range(3)]
    scores = {}
    for name, field in result.items():
        xyz, ids = points(field)
        metrics = shape(ref, xyz)
        overlaps = []
        rgb = []
        for j, (target, mask) in enumerate(views):
            image, fg = render.view(xyz, j)
            overlaps.append((mask & fg).sum() / max(1, (mask | fg).sum()))
            rgb.append(np.abs(image.astype(float) - target).mean())
        metrics.update(iou=float(np.mean(overlaps)), rgb=float(np.mean(rgb)))
        if name in groups:
            for layer in (4, 8, 16, 32):
                metrics[str(layer)] = edits.score(
                    ref, labels, xyz, groups[name][ids] // (32 // layer)
                )
        scores[name] = metrics
    return {"id": i, "category": category, "trace": trace, "scores": scores}


def summarize(rows):
    models = rows[0]["scores"].keys()
    summary = {}
    idx = np.random.default_rng(441).integers(len(rows), size=(10000, len(rows)))
    for key in ("iou", "rgb", "distance", "f1"):
        scores = {
            name: np.array([row["scores"][name][key] for row in rows])
            for name in models
        }
        summary[key] = {}
        for name, vals in scores.items():
            gain = (scores["learned"] - vals) * (1 if key in ("iou", "f1") else -1)
            summary[key][name] = {
                "mean": float(vals.mean()),
                "wins": int((gain > 0).sum()),
                "gain": float(gain.mean()),
                "interval": np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
            }
    for level in ("4", "8", "16", "32"):
        summary[level] = {}
        for name in ("learned", "grid"):
            records = [r["scores"][name][level] for r in rows]
            summary[level][name] = {
                k: float(np.mean([v[k] for v in records])) for k in records[0]
            }
    return summary


def run(split, n):
    with np.load(WEIGHTS) as w:
        models = {kind: Vocabulary(w, kind) for kind in ["grid", "learned"]}
        groups = {k: m.groups for k, m in models.items()}
        models["linear"] = Linear(w)
    with h5py.File(ROOT / "train0.h5") as f:
        training = f["data"][:]
    keys = np.stack([signature(masks(x)) for x in training])
    cases = cohort(split, n)
    jobs = [
        (split, i, ref, *proposals(masks(ref), models, training, keys), groups)
        for i, ref in cases
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = []
        for r in pool.map(evaluate, jobs):
            rows.append(r)
            if len(rows) % 8 == 0:
                print(split, len(rows), flush=True)
    stats = summarize(rows)
    print({k: round(v["mean"], 4) for k, v in stats["iou"].items()}, flush=True)
    print(
        [
            (
                k,
                [
                    (m, round(st["group_iou"], 3), round(st["nearest_iou"], 3))
                    for m, st in stats[k].items()
                ],
            )
            for k in ("4", "8", "16", "32")
        ],
        flush=True,
    )
    path = Path("run/assembly_" + split + ".json")
    path.write_text(
        json.dumps({"summary": stats, "cases": rows}, allow_nan=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    if "--confirm" in sys.argv:
        run("test", 128)
    else:
        run("val", 24)
