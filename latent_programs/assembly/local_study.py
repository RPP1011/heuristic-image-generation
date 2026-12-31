"""Compare local and spatial vocabularies on fixed new identities."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from . import coherence, edits
from .bench import cohort, shape
from .capacity import project
from .fetch import ROOT
from .local import FILE, Local, allocate, draw, extract, order
from .observe import fields
from .part_words import pack
from .partition import _hierarchy, partition
from .program import WEIGHTS, Linear, Vocabulary, points
from .program import pack as spatial_pack
from .render import view
from .rotate_data import shell
from .split_parts import divide

REPORT = Path("run/assembly_local.json")


def subjects():
    cases = cohort("test", 896)[768:]
    seen = set()
    for k in ("test", "replication", "pose", "budget", "memory", "contact_scores"):
        d = json.loads(Path(f"run/assembly_{k}.json").read_text())
        seen.update(
            d["test_ids"]
            if k == "contact_scores"
            else [r["id"] for r in d["rows" if k == "memory" else "cases"]]
        )
    assert (
        len(cases) == 128
        and len(seen) == 768
        and not seen.intersection(i for i, _ in cases)
    )
    return cases


def tie(words, scores):
    tied = words.copy()
    _, classes = np.unique(words[:, 3:7], axis=0, return_inverse=True)
    events = []
    for group in np.unique(classes):
        idx = np.flatnonzero(classes == group)
        if len(idx) > 1:
            best = int(scores[idx].sum(0).argmax())
            tied[idx, 7] = best
            events.append(
                {"parts": idx.tolist(), "id": best, "before": words[idx, 7].tolist()}
            )
    return tied, events


def precise(model, words, observations):
    labels, _ = divide(observations)
    result = []
    for j, (w, n) in enumerate(zip(words, allocate(words), strict=True)):
        cloud = observations[labels == j]
        mid = (cloud.min(0) + cloud.max(0)) * 0.5
        half = np.ptp(cloud, axis=0) / 2 + 1 / 32
        delta = np.empty((n, 3))
        delta[:, order(w)] = draw(model.bank[w[7]], n, 4)
        result.append(mid + half * delta)
    return np.vstack(result)


def variants(model, controls, ref):
    obs = shell(ref)
    words, trace = model.encode(obs)
    scores = extract(obs)[1] @ model.bank.T
    tied, events = tie(words, scores)
    programs = {"local": pack(words).hex(), "tied": pack(tied).hex()}
    xyz, labels = model.decode(words)
    raw = {
        "local": xyz,
        "mean": model.decode(words, mean=True)[0],
        "precise": precise(model, words, obs),
    }
    if programs["local"] != programs["tied"]:
        raw["tied"] = model.decode(tied)[0]
    x = fields(obs)
    for method, codec in controls.items():
        q = project(codec, x)
        programs[method] = spatial_pack(q).hex()
        raw[method] = points(codec.decode(q))[0]
    return raw, labels, programs, trace, events


def assess(job):
    i, ref, raw, labels, programs, trace, events = job
    targets = [view(ref, j)[1] for j in range(3)]
    scores = {}
    for name, xyz in raw.items():
        masks = np.stack([view(xyz, j)[1] for j in range(3)])
        iou = [
            (m & t).sum() / max(1, (m | t).sum())
            for m, t in zip(masks, targets, strict=True)
        ]
        scores[name] = {
            **shape(ref, xyz),
            **coherence.metrics(xyz, masks),
            "iou": float(np.mean(iou)),
        }
    scores.setdefault("tied", scores["local"])
    with h5py.File(ROOT / "test0.h5") as f:
        seg = f["seg"][i]
    xyz = raw["local"]
    assignments = {
        "local": labels,
        "upright5": list(_hierarchy(xyz, "height", 5))[-1],
        "upright3": partition(xyz),
    }
    click = {name: edits.score(ref, seg, xyz, v) for name, v in assignments.items()}
    return {
        "id": i,
        "programs": programs,
        "trace": trace,
        "events": events,
        "scores": scores,
        "click": click,
    }


def compare(rows, base):
    x = np.asarray(rows[base])
    idx = np.random.default_rng(573).integers(len(x), size=(10000, len(x)))
    out = {}
    for name, vals in rows.items():
        d = x - np.asarray(vals)
        out[name] = {
            "mean": float(np.mean(vals)),
            "base_minus_mean": float(d.mean()),
            "interval": np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
            "base_higher": int((d > 0).sum()),
        }
    return out


def summary(rows):
    out = {}
    for metric in ("iou", "distance", "f1", "loose2d", "loose3d", "area"):
        out[metric] = compare(
            {m: [r["scores"][m][metric] for r in rows] for m in rows[0]["scores"]},
            "local",
        )
    click = {m: [r["click"][m]["group_iou"] for r in rows] for m in rows[0]["click"]}
    click["near"] = [r["click"]["local"]["nearest_iou"] for r in rows]
    out["click"] = compare(click, "local")
    subset = [r for r in rows if r["programs"]["local"] != r["programs"]["tied"]]
    out["ties"] = {
        "eligible": sum(bool(r["events"]) for r in rows),
        "changed": len(subset),
        "changed_only": compare(
            {m: [r["scores"][m]["iou"] for r in subset] for m in ("local", "tied")},
            "local",
        )
        if subset
        else {},
    }
    return out


def main():
    with np.load(FILE) as w:
        model = Local(w)
    with np.load(WEIGHTS) as w:
        controls = {"region": Vocabulary(w, "learned"), "linear": Linear(w)}
    jobs = [(i, p, *variants(model, controls, p)) for i, p in subjects()]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(assess, jobs):
            rows.append(row)
            if len(rows) % 16 == 0:
                print(len(rows), flush=True)
    report = summary(rows)
    REPORT.write_text(
        json.dumps({"summary": report, "cases": rows}, allow_nan=False, indent=1) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
