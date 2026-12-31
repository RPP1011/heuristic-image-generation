"""Predeclared tracking and painting experiment. Truth is confined to scoring."""

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from motion.source import get, scenes
from motion.thread_truth import probes

from . import consensus, drift
from .corpus import OUT
from .geometry import body, component, decode, edit, scene
from .hidden import interval
from .tracker import DATES, bindings

METHOD = "combined"
FIELDS = (
    "fixed",
    "velocity",
    "chain",
    "camera",
    "bound",
    "sparse",
    "forecast",
    "model",
)


def hashkey(row):
    return hashlib.sha256(str(row).encode()).hexdigest()


def evaluate(s, second=False, development=False):
    tracker = consensus if second else drift
    if development == "paths":
        from . import paths as tracker
    elif development:
        from . import parallax as tracker
    cv2.setNumThreads(1)
    d = probes(s, 96)
    pos = d["clicks"]
    tag = str(s["id"])
    if not len(pos):
        return tag, [], []
    frames = dict(enumerate(s["rgb"]))
    types = bindings(frames[3], pos)[0]
    # Compute before any target RGB is processed by the recovery pass.
    earlier = {t: a for t, a in frames.items() if t not in DATES}
    held = dict(tracker.interpolate(earlier, pos))
    rows = []
    edits = []
    for t, r in tracker.recover(frames, pos):
        target = d["xy"][:, t]
        visible = d["visible"][:, t]
        controls = {
            "fixed": pos,
            "velocity": held[t]["chain"],
            "chain": r["chain"],
            "camera": r["camera"],
            "bound": r["bound"],
            "sparse": r["sparse"],
            "forecast": held[t][METHOD],
            "model": r[METHOD],
        }
        delta = np.stack(
            [np.linalg.norm(controls[k] - target, axis=1) for k in FIELDS], 1
        )
        blocked = d["blocked"][:, 4:t].any(1)
        point = held[t]["inter_" + METHOD]
        for i in np.flatnonzero(visible):
            rows.append(
                [
                    tag,
                    t,
                    int(i),
                    int(blocked[i]),
                    int(d["dynamic"][i]),
                    *delta[i].tolist(),
                ]
            )
            origin = np.linalg.norm(pos - pos[i], axis=1)
            other = (
                visible
                & (d["labels"] == d["labels"][i])
                & (origin >= 12)
                & (np.linalg.norm(target - target[i], axis=1) >= 12)
            )
            if not other.any():
                continue
            j = int(np.where(other, origin, np.inf).argmin())
            edits.append(
                {
                    "clip": tag,
                    "frame": t,
                    "index": int(i),
                    "sibling": j,
                    "dynamic": bool(d["dynamic"][i]),
                    "order": hashkey((tag, t, int(i))),
                    "types": types[[i, j]].tolist(),
                    "positions": point[[i, j]].round().astype(int).tolist(),
                    "initial": pos[[i, j]].astype(int).tolist(),
                    "truth": target[[i, j]].tolist(),
                    "label": int(d["labels"][i]),
                }
            )
    return tag, rows, sorted(edits, key=lambda x: x["order"])


def stamp(p, types):
    # Local coordinates in a common parent. Both siblings are in the program.
    anchor = np.rint(np.mean(p, axis=0)).astype(int)
    nodes = [
        component(k, x, y, 5, 5, 0, [13, 16, 18], [3, 3, 3])
        for k, (x, y) in zip(types, np.asarray(p) - anchor, strict=True)
    ]
    return scene([body(*anchor, nodes)], 128, [16] * 3)


def measure(candidate, seg, method):
    p = candidate["positions"]
    if method == "exchange":
        p = p[::-1]
    if method == "fixed":
        p = candidate["initial"]
    z = stamp(p, candidate["types"])
    changed = edit(z, "one", 0, 0, rgb=[31, 2, 7])
    impact = abs(decode(z).astype(int) - decode(changed)).sum(2)
    y, x = np.indices(impact.shape)
    a, b = candidate["truth"]
    obj = (seg == candidate["label"]) & ((x - a[0]) ** 2 + (y - a[1]) ** 2 <= 36)
    sib = (x - b[0]) ** 2 + (y - b[1]) ** 2 <= 9
    peak = int(impact[obj].max(initial=0))
    leak = int(impact[sib].sum())
    center = np.array([(impact * x).sum(), (impact * y).sum()]) / max(1, impact.sum())
    err = float(np.linalg.norm(center - a))
    return {
        "hit": int(peak >= 24 and leak == 0 and err <= 6),
        "peak": peak,
        "leak": leak,
        "error": err,
    }


def edit_report(by_id, seg, folder=OUT):
    picks = []
    for j in range(max(map(len, by_id.values()))):
        for key in sorted(by_id, key=hashkey):
            if len(by_id[key]) > j:
                picks.append(by_id[key][j])
    picks = picks[:100]
    assert len(picks) == 100
    scores = defaultdict(list)
    methods = ("model", "exchange", "fixed")
    for c in picks:
        c["result"] = {k: measure(c, seg[c["clip"]][c["frame"]], k) for k in methods}
        scores[c["clip"]].append([c["result"][k]["hit"] for k in methods])
    # Whole clip resampling. Preserve row weighting over the 100 edits.
    sums = np.array([np.sum(a, 0) for a in scores.values()])
    counts = np.array([len(a) for a in scores.values()])
    take = np.random.default_rng(734721).integers(len(sums), size=(4000, len(sums)))
    boots = sums[take].sum(1) / counts[take].sum(1)[:, None]
    (folder / "edits.json").write_text(json.dumps(picks, indent=1) + "\n")
    return {
        "hits": dict(zip(methods, sums.sum(0).tolist(), strict=True)),
        "clips": len(scores),
        "dynamic": sum(x["dynamic"] for x in picks),
        "paired_difference_95": {
            k: np.quantile(boots[:, 0] - boots[:, i], [0.025, 0.975]).tolist()
            for i, k in enumerate(methods)
            if i
        },
    }


def write(rows, edits, folder=OUT):
    data = np.array(rows, dtype=float)
    clip = data[:, 0].astype(int)
    blocked = data[:, 3].astype(bool)
    dynamic = data[:, 4].astype(bool)
    hits = (data[:, 5:] <= 6).astype(float)
    np.savez_compressed(
        folder / "motion-errors.npz",
        data=data,
        fields=["clip", "frame", "index", "blocked", "dynamic", *FIELDS],
    )
    result = {"edits": edits, "all_ids": np.unique(clip).tolist()}
    for key, sel in [
        ("returns", blocked),
        ("all", np.ones(len(data), bool)),
        ("dynamic_return", blocked & dynamic),
        ("static_return", blocked & ~dynamic),
    ]:
        values = np.stack(
            [hits[(clip == k) & sel].mean(0) for k in np.unique(clip[sel])]
        )
        result[key] = {
            "n": int(sel.sum()),
            "clips": len(values),
            "pck6": dict(zip(FIELDS, interval(values), strict=True)),
            "gain": dict(zip(FIELDS, interval(values[:, [-1]] - values), strict=True)),
        }
    (folder / "temporal.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["returns"], result["edits"])


def main():
    import argparse
    from functools import partial

    parser = argparse.ArgumentParser()
    parser.add_argument("--second", action="store_true")
    second = parser.parse_args().second
    folder = OUT / "second" if second else OUT
    spec = json.loads((folder / "challenge.json").read_text())
    previous = (
        set(json.loads((OUT / "temporal.json").read_text())["all_ids"])
        if second
        else set()
    )
    found = {}
    seg = {}
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for shard, h in spec["movi"].items():
            assert get("test", int(shard)) == h
            batch = list(scenes("test", int(shard), True))
            for s in batch:
                k = str(s["id"])
                assert k not in seg and int(k) not in previous
                seg[k] = s["seg"]
            for key, values, picks in pool.map(partial(evaluate, second=second), batch):
                rows.extend(values)
                found[key] = picks
            print(shard, len(found), flush=True)
    write(rows, edit_report(found, seg, folder), folder)


if __name__ == "__main__":
    main()
