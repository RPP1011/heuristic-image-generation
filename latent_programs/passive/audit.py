"""Post-hoc localization and tracking checks on frozen models. No refitting."""

import json
from pathlib import Path

import numpy as np

from tree.evaluate import point_target

from .evaluate import clicks
from .learn import DEV, HELD, ROOT, load_tracks
from .program import prepare


def query_scores(labels, target, click):
    # Exact expectation for one uniformly sampled point on the reference part.
    hits = np.bincount(labels[target], minlength=int(labels.max()) + 1)
    sizes = np.bincount(labels)
    score = hits / (sizes + target.sum() - hits)
    p = hits / hits.sum()
    keys = np.flatnonzero(hits)
    rank = keys[np.argsort(-hits[keys] / sizes[keys])]
    # Upper bound on IoU over all unions of groups. For a given IoU, an
    # additional group helps iff hits / false positives exceeds that IoU.
    joined = np.cumsum(hits[rank]) / (target.sum() + np.cumsum((sizes - hits)[rank]))
    return {
        "centroid": float(score[labels[click]]),
        "uniform": float(p @ score),
        "best_single": float(score.max()),
        "best_union": float(joined.max()),
        "intersected": len(keys),
        "click_purity": float(p @ p),
    }


def inspect(name):
    m = prepare(name)
    tracks = load_tracks(name)
    n = tracks.shape[1]
    with np.load(ROOT / f"{name}_eval.npz") as ref:
        matrices = ref["transforms"]
        links = ref["links"][-1][tuple(m["idx"])]
    all_moved = np.max(np.abs(matrices - np.eye(4)), axis=(0, 2, 3)) > 1e-4
    reference = links[:n]
    drift = []
    for lag in (1, 3, 6, 10):
        q = point_target(tracks[0], reference, matrices[10 - lag])
        e = np.linalg.norm(q - tracks[lag], axis=1)
        planned = np.linalg.norm(q - tracks[0], axis=1)
        active = all_moved[reference]
        drift.append(
            {
                "lag": lag,
                "error_mm": float(e[active].mean() * 1000),
                "motion_mm": float(planned[active].mean() * 1000),
                "static_mm": float(e[~active].mean() * 1000),
            }
        )
    test = np.arange(len(links)) >= n
    items = clicks(m["xyz"], links, matrices, test)
    detail = {}
    for method in ("local", "space", "recent", "offset", "part"):
        labels = m[method][m["neighbor"][n:]]
        detail[method] = [query_scores(labels, q[links[n:]], i - n) for i, q in items]
    return {"name": name, "drift": drift, "detail": detail}


def run():
    rows = [inspect(name) for name in DEV + HELD]
    held = rows[len(DEV) :]
    mean = {
        method: {
            key: float(
                np.mean([np.mean([q[key] for q in r["detail"][method]]) for r in held])
            )
            for key in scores[0]
        }
        for method, scores in held[0]["detail"].items()
    }
    drift = [
        {k: float(np.mean([r["drift"][i][k] for r in held])) for k in lag}
        for i, lag in enumerate(held[0]["drift"])
    ]
    out = {"held": mean, "drift": drift, "robots": rows}
    print(mean, drift)
    Path("run/passive_audit.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
