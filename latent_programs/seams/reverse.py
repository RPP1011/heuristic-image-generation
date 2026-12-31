"""Hold displacement lengths and interpolation fixed while reversing direction."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from contours.episodes import episodes
from contours.fit import XY, register
from discovery.hidden import interval
from quality.fit import blur

from .fit import view
from .landmarks import ROOT, light
from .refine import alignment, disagreement


def compare(group, info):
    images, signs, _ = register(group)
    mask = signs.min(0) > 0
    delta = alignment(images)
    assert int(mask.sum()) == info["sites"]
    if not mask.any():
        return None

    def evaluate(v):
        energy = float(
            np.mean([abs(im - blur(im, 2.4))[mask].mean() for im in map(light, v)])
        )
        return [*disagreement(v, mask), energy]

    def warp(offset):
        return np.stack(
            [
                cv2.remap(
                    im, field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                for im, field in zip(images, XY + offset, strict=True)
            ]
        )

    old, reverse, new = evaluate(images), evaluate(warp(-delta)), evaluate(warp(delta))
    assert old[:2] == info["before"] and new[:2] == info["after"]
    return [old, reverse, new]


def measure(item):
    cv2.setNumThreads(1)
    word, rows, modes = item
    pool = dict(rows)

    @lru_cache(maxsize=20)
    def get(uid):
        return view((uid, pool[uid]))

    values = []
    for m in modes:
        group = [
            (get(uid), flip)
            for uid, flip in zip(m["sources"], m["mirror"], strict=True)
        ]
        values.append(compare(group, m["correspondence"]))
    return word, values


if __name__ == "__main__":
    rows = {}
    for phase, name in [("fit", "base"), ("lessons", "lessons")]:
        sources = json.loads((ROOT / (name + "-sources.json")).read_text())
        with ProcessPoolExecutor(max_workers=3) as workers:
            jobs = [(w, v, sources[w]) for w, v in sorted(episodes(phase).items())]
            rows.update(workers.map(measure, jobs))
        print(name, len(rows), flush=True)
    x = np.stack(
        [
            np.mean([t for t in v if t is not None], axis=0)
            for v in rows.values()
            if any(t is not None for t in v)
        ]
    )
    report = {
        "fields": ["luma_disagreement", "chroma_disagreement", "luma_magnitude"],
        "conditions": ["initial", "reverse", "aligned"],
        "mean": interval(x),
        "delta": interval(x[:, [-1]] - x),
        "rows": rows,
    }
    (ROOT / "reverse.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report["mean"], report["delta"])
