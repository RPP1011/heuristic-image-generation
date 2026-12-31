"""Measure line coherence, matching and appearance in complete exterior regions."""

import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from contours.focus_report import regions
from discovery.hidden import interval
from discovery.review import tasks
from quality.report import LABELS, collect, galleries
from seams.gallery import compare

from . import guided, uniform
from .data import ROOT
from .report import MODELS, score

ALL = MODELS + [uniform, guided]


def coherence(image, exterior):
    gray = cv2.cvtColor(image.astype("f"), cv2.COLOR_RGB2GRAY)
    dy, dx = np.gradient(cv2.GaussianBlur(gray, (0, 0), 1.0))
    xx, xy, yy = cv2.GaussianBlur(
        np.stack([dx * dx, dx * dy, dy * dy], axis=2), (0, 0), 3
    ).transpose(2, 0, 1)
    trace = (xx + yy)[exterior]
    gap = np.hypot(xx - yy, 2 * xy)[exterior]
    return float(gap.sum() / max(trace.sum(), 1e-7))


def process(jobs):
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        arcs = [
            stack.enter_context(ZipFile(model.ROOT / "images.zip")) for model in ALL
        ]
        rows = {}
        for key, (_, terms, seed) in jobs:
            args = (" ".join(terms), seed)
            old = MODELS[0].plan(*args)
            masks = regions(old["groups"][1:])
            levels = []
            for model in [uniform, guided]:
                record = []
                probe = model.plan(*args, measure=record)
                assert probe["groups"][1:] == old["groups"][1:]
                levels.append(record)
            assert levels[0][0] == levels[1][0]
            images = [
                np.array(Image.open(io.BytesIO(arc.read(key + ".png")))) for arc in arcs
            ]
            values = [[*score(pic, masks), coherence(pic, masks[1])] for pic in images]
            rows[key] = {"values": values, "rms": levels, "same_subjects": True}
        return rows


def evaluate():
    jobs = list(tasks().items())
    rows = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(
            process, [jobs[i : i + 10] for i in range(0, len(jobs), 10)]
        ):
            rows.update(batch)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    groups = defaultdict(lambda: defaultdict(list))
    early = json.loads((ROOT / "rows.json").read_text())
    for key, (kind, terms, seed) in jobs:
        r = rows[key]["values"]
        assert [v[:3] for v in r[:3]] == early[key]["values"]
        groups[kind][seed if kind == "pair" else terms[0]].append(r)
    levels = np.stack([r["rms"] for r in rows.values()])
    doc = {
        "methods": ["earlier", "mean", "sample", "uniform", "guided"],
        "fields": ["inside", "outside", "flat", "coherence"],
        "max_rms_mismatch": float(np.abs(levels[:, 0, 1] - levels[:, 1, 1]).max()),
    }
    for k, units in groups.items():
        x = np.stack([np.mean(v, 0) for v in units.values()])
        assert np.isfinite(x).all()
        d = doc[k] = {
            "units": len(x),
            "means": interval(x),
            "guided_minus": interval(x[:, [-1]] - x),
        }
        print(
            k,
            np.round(d["means"], 4)[:, :, 0],
            np.round(d["guided_minus"][-2], 5),
            flush=True,
        )
    (ROOT / "coherence.json").write_text(json.dumps(doc, indent=1) + "\n")
    (ROOT / "coherence-rows.json").write_text(json.dumps(rows, indent=1) + "\n")


def sheets():
    compare(
        "The same subjects in five settings   /   First six prompts",
        [m.ROOT for m in ALL],
        ["Earlier", "Mean", "Independent samples", "Uniform sharing", "Guided sharing"],
        ROOT / "guided",
    )
    for old, new in [(MODELS[-1], uniform), (uniform, guided)]:
        results = {"fields": LABELS, "groups": collect(new.ROOT, old.ROOT)}
        (new.ROOT / "report.json").write_text(json.dumps(results, indent=1) + "\n")
        galleries(new.ROOT, old.ROOT)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    sheets()
    evaluate()
