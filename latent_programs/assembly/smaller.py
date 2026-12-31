"""Follow-up on all other eligible clicks. Keep each identity's total weight equal."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from .edits import clicks
from .fetch import ROOT
from .program import WEIGHTS, Vocabulary, points, unpack
from .replicate import REPORT, compare, groups, paint, selections


def other_queries(job):
    row, xyz, slots = job
    parts = groups(xyz, slots)
    with h5py.File(ROOT / "test0.h5") as f:
        ref = f["data"][row["id"]]
        labels = f["seg"][row["id"]]
    tests = clicks(ref, labels, xyz, parts["cut"])
    others = []
    memo = {}
    for test in tests:
        if test["label"] == row["query"]["label"]:
            assert test == row["query"]
            continue
        target = labels == test["label"]
        visible = {}
        masks = selections(xyz, parts, test["snap"])
        actual = [paint(ref, target, j) for j in range(3)]
        for name, mask in masks.items():
            visible[name] = []
            for j, truth in enumerate(actual):
                key = (j, mask.tobytes())
                if key not in memo:
                    memo[key] = paint(xyz, mask, j)
                pred = memo[key]
                visible[name].append(
                    float((truth & pred).sum() / max(1, (truth | pred).sum()))
                )
        others.append(
            {"query": test, "pixels": visible, "fraction": float(target.mean())}
        )
    assert len(others) == len(tests) - 1
    return {"id": row["id"], "others": others}


def summary(cases):
    eligible = [queries for queries in cases if queries]
    matrix = {
        k: [np.mean([q["pixels"][k] for q in queries]) for queries in eligible]
        for k in eligible[0][0]["pixels"]
    }
    idx = np.random.default_rng(112).integers(
        len(eligible), size=(10000, len(eligible))
    )
    return {
        "n": len(eligible),
        "queries": sum(map(len, eligible)),
        "results": compare(matrix, idx),
    }


def main():
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    primary = json.loads(REPORT.read_text())["cases"]
    jobs = []
    for row in primary:
        xyz, ids = points(model.decode(unpack(bytes.fromhex(row["trace"]["hex"]))))
        jobs.append((row, xyz, model.groups[ids]))
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(other_queries, jobs):
            rows.append(r)
            if len(rows) % 16 == 0:
                print(len(rows), flush=True)
    all_queries = [[p, *r["others"]] for p, r in zip(primary, rows, strict=True)]
    stats = {
        "all": summary(all_queries),
        "others": summary([r["others"] for r in rows]),
    }
    print(stats)
    Path("run/assembly_smaller.json").write_text(
        json.dumps({"summary": stats, "cases": rows}, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
