"""Old development clips only. No access to fresh challenge cases."""

import cv2
import numpy as np

from motion.source import scenes
from motion.thread_truth import probes

from .drift import interpolate as forecast
from .drift import recover as trace
from .tracker import DATES


def dev(i):
    cv2.setNumThreads(1)
    rows = []
    for s in scenes("test", i, True):
        d = probes(s, 96)
        pos = d["clicks"]
        if not len(pos):
            continue
        movie = dict(enumerate(s["rgb"]))
        est = dict(forecast({k: v for k, v in movie.items() if k not in DATES}, pos))
        scores = []
        for t, q in trace(movie, pos):
            choice = d["visible"][:, t]
            ret = d["blocked"][:, 4:t].any(1)
            r = {**q, **{"f_" + k: v for k, v in est[t].items()}}
            names = list(r)
            error = np.stack(
                [np.linalg.norm(v - d["xy"][:, t], axis=1) for v in r.values()], axis=1
            )
            scores.append(np.column_stack([ret, d["dynamic"], error <= 6])[choice])
        x = np.vstack(scores)
        rows.append(x)
    print(i, names)
    for kind in ("all", "return", "dynamic", "static"):
        means = []
        for x in rows:
            if kind != "all":
                x = x[x[:, 0] == 1]
            if kind in ("dynamic", "static"):
                x = x[x[:, 1] == (kind == "dynamic")]
            if len(x):
                means.append(x[:, 2:].mean(0))
        print(kind, len(means), np.mean(means, axis=0).round(3))


if __name__ == "__main__":
    dev(24)
    dev(25)
