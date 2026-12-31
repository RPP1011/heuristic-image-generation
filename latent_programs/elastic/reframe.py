"""Apply and audit the predeclared follow-up on all ordered pairs."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from affinity.edits import png
from discovery.generate import parse
from discovery.geometry import decode
from discovery.hidden import interval
from discovery.review import tasks
from recurrence.render import summarize

from . import fixed, generate
from .data import ROOT
from .frame import adjust, limits
from .render import measure


def worker(item):
    cv2.setNumThreads(1)
    k, (_, terms, seed) = item
    z = generate.plan(" ".join(terms), seed)
    groups = z["groups"][1:]

    def xy():
        return np.array([[g["x"], g["y"]] for g in groups])

    before = xy()
    clipped, feasible = adjust(groups, parse(" ".join(terms), fixed.vocabulary())[1])
    after = xy()
    outside = False
    for p, g in zip(after, groups, strict=True):
        a, b = limits(g)
        outside |= bool(((p + a < -1e-7) | (p + b > 256 + 1e-7)).any())
    stripped = {
        **z,
        "groups": [z["groups"][0]]
        + [{k: v for k, v in g.items() if k not in ("x", "y")} for g in groups],
    }
    digest = hashlib.sha256(
        json.dumps(stripped, separators=(",", ":")).encode()
    ).hexdigest()
    row = {
        "before": clipped,
        "after": outside,
        "feasible": feasible,
        "move": (after - before).tolist(),
        "without_xy": digest,
        "values": measure(z, terms[1]),
    }
    return k, row, png(decode(z))


def run():
    prior = json.loads((ROOT / "geometry-rows.json").read_bytes())
    records = {}
    pairs = {}
    with (
        ProcessPoolExecutor(max_workers=2) as pool,
        ZipFile(ROOT / "framed.zip", "w") as arc,
    ):
        suite = tasks()
        jobs = [(k, v) for k, v in suite.items() if v[0] == "pair"]
        for k, row, image in pool.map(worker, jobs):
            assert row["without_xy"] == prior[k][-1]["without_xy"]
            records[k] = [prior[k][-1], row]
            arc.writestr(ZipInfo(k + ".png"), image)
            pairs.setdefault(suite[k][2], []).append(
                np.linalg.norm(row["move"], axis=1).mean()
            )
    result = summarize(records, ("bent", "translated"))
    result.update(
        displacement=interval(np.array(list(pairs.values())).mean(1)),
        moved=sum(any(np.array(row["move"]).ravel()) for _, row in records.values()),
        clipped=[
            sum(row[t] for _, row in records.values()) for t in ("before", "after")
        ],
        infeasible=sum(not row["feasible"] for _, row in records.values()),
    )
    print(
        {k: v for k, v in result.items() if k not in ("means", "fields", "minus_prior")}
    )
    result["records"] = records
    (ROOT / "frame.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    run()
