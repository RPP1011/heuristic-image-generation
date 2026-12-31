"""Decompose changes on the previously frozen trial set using the actual measurements."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from zipfile import ZipFile

import cv2
import numpy as np

from confluence.data import ROOT as PRIOR
from discovery.hidden import interval
from discovery.review import tasks

from .data import OPTIONS, ROOT
from .field import statistics
from .generate import constraints
from .trials import FOLDERS, save


def analyze(item):
    cv2.setNumThreads(1)
    (_, terms, seed), pics = item
    p, _ = constraints(" ".join(terms), seed)
    observed = statistics(p["nodes"])[0][..., 0] > 0
    n = observed.reshape(64, 2, 64, 2).sum((1, 3))
    zone = np.where(n == 4, 0, np.where(n == 0, 2, 1)).repeat(4, 0).repeat(4, 1)
    images = [
        cv2.imdecode(np.frombuffer(v, "u1"), cv2.IMREAD_COLOR).astype("f") for v in pics
    ]
    residual = []
    for v in images:
        gray = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
        residual.append((gray - cv2.GaussianBlur(gray, (0, 0), 1)) ** 2)
    changes = [
        abs(v - u).mean(2)
        for u, v in zip(
            images[:-1] + [images[0]], images[1:] + [images[3]], strict=True
        )
    ]
    rows = []
    for k in range(3):
        mask = zone == k
        count = mask.sum()
        if count:
            rows.append(
                np.r_[
                    count,
                    np.array([c[mask].mean() for c in changes]),
                    np.sqrt([r[mask].mean() for r in residual]),
                ]
            )
        else:
            rows.append(np.r_[0, np.full(8, np.nan)])
    return np.array(rows)


def run():
    records = tasks()
    with ExitStack() as stack, ProcessPoolExecutor(3) as pool:
        arcs = [
            stack.enter_context(ZipFile(root / "images.zip"))
            for root in [PRIOR, *FOLDERS]
        ]

        def items():
            for key, t in records.items():
                yield t, [a.read(key + ".png") for a in arcs]

        rows = np.stack(list(pool.map(analyze, items(), chunksize=3)))
    columns = [
        "pixels",
        "detail-prior",
        "context-detail",
        "linked-context",
        "linked-prior",
        *OPTIONS,
    ]
    labels = ["interior", "rim", "exterior"]
    np.savez_compressed(
        ROOT / "local.npz",
        ids=list(records),
        columns=columns,
        zones=labels,
        values=rows,
    )
    out = {
        "columns": columns,
        "zones": labels,
        "missing": (rows[:, :, 0] == 0).sum(0).tolist(),
    }
    for kind in ["base", "novel", "pair"]:
        groups = defaultdict(list)
        for (k, t, s), row in zip(records.values(), rows, strict=True):
            if kind == k:
                groups[s if k == "pair" else t[0]].append(row)
        a = np.stack([np.nanmean(g, 0) for g in groups.values()])
        out[kind] = []
        for zone in range(3):
            x = a[:, zone]
            x = x[np.isfinite(x).all(1)]
            out[kind].append(
                {
                    "units": len(x),
                    "means": interval(x),
                    "fine_change": interval(x[:, -1] - x[:, -4]),
                }
            )
        print(kind, np.round(np.nanmean(a, 0), 3), flush=True)
    save(ROOT, "local", out)


if __name__ == "__main__":
    run()
