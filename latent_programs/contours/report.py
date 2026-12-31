"""Paired appearance and silhouette diagnostics. No inference from review scores."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations

import cv2
import numpy as np

from discovery.hidden import interval
from discovery.review import SET
from quality.generate import ROOT as PREVIOUS
from quality.generate import plan as previous
from quality.report import LABELS, collect, galleries

from .generate import ROOT, plan


def silhouette(group):
    xy = np.array([(p["x"], p["y"]) for p in group["parts"] if p["opacity"] >= 16])
    # All subjects use aligned four-pixel cells in their parent's frame.
    xy -= xy.min(0)
    assert not (xy % 4).any()
    xy //= 4
    h, w = xy.max(0)[::-1] + 1
    shape = np.zeros((h, w), np.uint8)
    shape[xy[:, 1], xy[:, 0]] = 1
    scale = 128 / max(w, h)
    width, height = round(w * scale), round(h * scale)
    left, top = (128 - width) // 2, (128 - height) // 2
    mask = np.zeros((128, 128), bool)
    mask[top : top + height, left : left + width] = cv2.resize(
        shape, (width, height), interpolation=cv2.INTER_NEAREST
    )
    return mask


def dispersion(planner, word):
    shapes = [silhouette(planner(word, s)["groups"][1]) for s in SET["seeds"]]
    values = [1.0 - (a & b).sum() / (a | b).sum() for a, b in combinations(shapes, 2)]
    return [float(np.mean(values)), len({s.tobytes() for s in shapes})]


def evaluate(word, planners):
    cv2.setNumThreads(1)
    return word, [dispersion(fn, word) for fn in planners]


def silhouettes(planners=(previous, plan)):
    with ProcessPoolExecutor(max_workers=3) as pool:
        units = dict(
            pool.map(
                partial(evaluate, planners=planners),
                SET["words"] + list(SET["lessons"]),
            )
        )
    stats = {"columns": ["jaccard_distance", "distinct"], "by_word": units}
    for kind, keys in [
        ("base", SET["words"]),
        ("novel", SET["lessons"]),
        ("all", units),
    ]:
        x = np.array([units[k] for k in keys])
        stats[kind] = {
            "old": interval(x[:, 0]),
            "new": interval(x[:, 1]),
            "difference": interval(x[:, 1] - x[:, 0]),
            "distinct_counts": [Counter(v.tolist()) for v in x[:, :, 1].astype(int).T],
        }
    return stats


if __name__ == "__main__":
    cv2.setNumThreads(1)
    report = {
        "silhouettes": silhouettes(),
        "fields": LABELS,
        "groups": collect(ROOT, PREVIOUS),
        "coco_validation": interval(np.load(PREVIOUS / "validation.npz")["features"]),
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    galleries(ROOT, PREVIOUS)
