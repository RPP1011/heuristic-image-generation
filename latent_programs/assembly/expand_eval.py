"""Whole-label edits after a rigid turn. See EXPAND.md for the frozen screen."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .bench import cohort
from .fetch import ROOT
from .local import FILE, Local
from .local_study import compare
from .persist import observe
from .persist_eval import questions, shift
from .pose_transfer import boundaries, iou
from .range_study import overlap, rendered
from .rotate_data import split
from .rotor import angle
from .selection import expand, selected, transport

REPORT = Path("run/assembly_expand.json")
GEOMETRY = {
    "expand": "refresh",
    "clicked": "refresh",
    "height_refresh": "refresh",
    "nearest": "refresh",
    "height": "height",
    "replay": "replay",
}


def evaluate(case):
    i, p = case
    t = split(i, p)
    with np.load(FILE) as w:
        model = Local(w)
    outputs, bands, pose, trace = observe(model, t.a, t.b)
    base, first = outputs["replay"]
    updated, ids = outputs["refresh"]  # IDs have already been mapped to source order.
    old_to_new = np.array(trace["update"]["old_to_new"])
    cuts = boundaries(base, bands)
    height = np.searchsorted(cuts, updated[:, 1])
    trees = {k: cKDTree(outputs[k][0]) for k in ("refresh", "replay", "height")}

    # All scoring masks and the simulated source click use external labels.
    with h5py.File(ROOT / "test0.h5") as f:
        seg = f["seg"][i]
    src, ref = p[t.source_ids], p[t.reference_ids]
    queries, _ = questions(
        src, ref, seg[t.source_ids], seg[t.reference_ids], components=False
    )
    probe = ref @ t.rotation @ pose.T
    indices = {k: tree.query(probe)[1] for k, tree in trees.items()}
    result = {
        "id": i,
        "angle": angle(t.rotation, pose),
        "codes": {k: trace[k] for k in ("source", "fresh", "refresh", "pose")},
        "old_to_new": old_to_new.tolist(),
        "thresholds": cuts.tolist(),
        "semantic": [],
        "views": {},
    }
    for rank, (label, j, truth) in enumerate(queries):
        snap = int(trees["replay"].query(src[j])[1])
        nearest = int(trees["refresh"].query(base[snap])[1])
        word = expand(first, bands, snap)
        updated_word = transport(word, old_to_new)
        masks = {
            "expand": selected(old_to_new[ids], updated_word),
            "clicked": ids == first[snap],
            "height_refresh": height == bands[snap],
            "nearest": ids == ids[nearest],
            "height": outputs["height"][1] == bands[snap],
            "replay": selected(first, word),
        }
        assert np.array_equal(masks["expand"], selected(ids, word))
        scores = {
            k: iou(mask[indices[GEOMETRY[k]]], truth) for k, mask in masks.items()
        }
        result["semantic"].append(
            {
                "label": label,
                "sample": j,
                "snap": snap,
                "source": int(first[snap]),
                "band": int(bands[snap]),
                "word": word,
                "updated_word": updated_word,
                "size": int(truth.sum()),
                "scores": scores,
            }
        )
        if rank:
            continue
        dx = 0.125 if src[j, 0] < 0 else -0.125
        result["shift_steps"] = int(dx * 32)
        target, orange = rendered(shift(ref, truth, dx, t.rotation), truth)
        for k, mask in masks.items():
            cloud = outputs[GEOMETRY[k]][0]
            fg, paint = rendered(shift(cloud, mask, dx, pose), mask)
            result["views"][k] = {
                "iou": overlap(fg, target),
                "paint": overlap(paint, orange),
                "count": int(mask.sum()),
            }
    return result


def summarize(cases):
    eligible = [r for r in cases if r["semantic"]]
    counts = Counter(q["word"].bit_count() for r in eligible for q in r["semantic"])
    info = {
        "objects": len(cases),
        "eligible": len(eligible),
        "clicks": sum(counts.values()),
        "pieces_per_click": dict(sorted(counts.items())),
        "visible_multi_piece": sum(
            r["semantic"][0]["word"].bit_count() > 1 for r in eligible
        ),
    }
    scores = {
        "semantic": compare(
            {
                k: [np.mean([q["scores"][k] for q in r["semantic"]]) for r in eligible]
                for k in GEOMETRY
            },
            "expand",
        )
    }
    for name in ("paint", "iou"):
        scores[name] = compare(
            {k: [np.mean(r["views"][k][name]) for r in eligible] for k in GEOMETRY},
            "expand",
        )
    checks = {
        metric: {
            k: scores[metric][k]["interval"][0] > 0
            for k in ("clicked", "height_refresh")
        }
        for metric in ("semantic", "paint")
    }
    return {
        "counts": info,
        "summary": scores,
        "checks": checks,
        "passed": all(all(row.values()) for row in checks.values()),
        "cases": cases,
    }


def main():
    subjects = cohort("test", 1408)[1280:]
    previous = json.loads(Path("run/assembly_resample.json").read_text())["cases"]
    assert len(subjects) == 128 and subjects[0][0] > max(r["id"] for r in previous)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = []
        for row in pool.map(evaluate, subjects):
            rows.append(row)
            if len(rows) % 16 == 0:
                print(len(rows), flush=True)
    result = summarize(rows)
    REPORT.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=1))


if __name__ == "__main__":
    main()
