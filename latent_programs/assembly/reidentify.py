"""Gallery search on unlabeled shells, followed by rigid matching of five candidates."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from .fetch import ROOT
from .recognize import evaluate
from .register import align
from .rotate_data import trials
from .rotor import pack_rotation


def rerank(job):
    cloud, short = job
    scores = []
    for sid, source in short:
        estimate, trace = align(source, cloud)
        scores.append(
            {
                "index": sid,
                "distance": trace["refine_error"],
                "pose": pack_rotation(estimate["refine"]).hex(),
            }
        )
    return sorted(scores, key=lambda v: v["distance"])


def scores(ranks):
    v = np.array(ranks)
    return {
        "top1": float(np.mean(v == 1)),
        "top5": float(np.mean(v <= 5)),
        "mrr": float(np.mean(1 / v)),
        "mean_rank": float(np.mean(v)),
        "median_rank": float(np.median(v)),
        "ranks": ranks,
    }


def retrieve(a, b):
    report = evaluate(a, b)
    prior = report["methods"]["geometry"]
    jobs = [
        (target, [(i, a[i]) for i in row[:5]])
        for target, row in zip(b, prior["top10"], strict=True)
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        orders = list(pool.map(rerank, jobs))
    ranks = []
    for i, order in enumerate(orders):
        ids = [v["index"] for v in order]
        ranks.append(ids.index(i) + 1 if i in ids else prior["ranks"][i])
    report["methods"]["rerank"] = {**scores(ranks), "shortlist": orders}
    return report


def paired(methods):
    idx = np.random.default_rng(991).integers(
        len(methods["geometry"]["ranks"]),
        size=(10000, len(methods["geometry"]["ranks"])),
    )
    out = {}
    for a, b in [
        ("geometry", "eigenvalues"),
        ("rerank", "geometry"),
        ("rerank", "eigenvalues"),
    ]:
        gain = (np.array(methods[a]["ranks"]) == 1).astype(int) - (
            np.array(methods[b]["ranks"]) == 1
        )
        out[a + "-" + b] = {
            "gain": float(gain.mean()),
            "interval": np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
        }
    return out


def main(confirm):
    cases = trials(confirm)
    ids = [c.row for c in cases]
    a, b = [c.a for c in cases], [c.b for c in cases]
    report = retrieve(a, b)
    report.update(ids=ids, paired=paired(report["methods"]))
    # Category restriction only after the primary retrieval experiment.
    with h5py.File(ROOT / ("test0.h5" if confirm else "val0.h5")) as f:
        labels = f["label"][ids, 0]
    # Compare the same descriptor within each label. Avoid trivial singletons.
    splits = []
    for label in np.unique(labels):
        group = np.flatnonzero(labels == label)
        if len(group) < 2:
            continue
        scores_by_group = evaluate([a[i] for i in group], [b[i] for i in group])
        splits.append(
            {
                "indices": group.tolist(),
                "top1": {m: r["top1"] for m, r in scores_by_group["methods"].items()},
            }
        )
    if splits:
        sizes = [len(r["indices"]) for r in splits]
        report["within_category"] = {
            "eligible": sum(sizes),
            "chance": len(sizes) / sum(sizes),
            "groups": splits,
            "top1": {
                k: float(np.average([r["top1"][k] for r in splits], weights=sizes))
                for k in splits[0]["top1"]
            },
        }
    path = Path("run/assembly_identity.json") if confirm else ROOT / "identity_val.json"
    path.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print({k: v["top1"] for k, v in report["methods"].items()}, report["paired"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm", action="store_true")
    main(p.parse_args().confirm)
