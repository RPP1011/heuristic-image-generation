"""Subject equality, exterior and interior measurements, and complete galleries."""

import io
import itertools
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
from referents import generate as previous
from seams.gallery import compare

from . import generate, mean
from .data import ROOT

MODELS = [previous, mean, generate]


def score(image, masks):
    gray = cv2.cvtColor(image.astype("f"), cv2.COLOR_RGB2GRAY)
    power = (gray - cv2.GaussianBlur(gray, (0, 0), 2)) ** 2
    contrast = [float(np.sqrt(power[m].mean())) if m.any() else None for m in masks]
    exterior = masks[1].reshape(16, 16, 16, 16).all((1, 3))
    std = gray.reshape(16, 16, 16, 16).std((1, 3))
    blank = float((std[exterior] < 2).mean()) if exterior.any() else None
    return contrast + [blank]


def batch(jobs):
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        arcs = [
            stack.enter_context(ZipFile(module.ROOT / "images.zip"))
            for module in MODELS
        ]
        results = {}
        for key, (kind, terms, seed) in jobs:
            prompt = " ".join(terms)
            old = previous.plan(prompt, seed)
            programs = [old, mean.plan(prompt, seed), generate.plan(prompt, seed)]
            for state in programs[1:]:
                assert old["groups"][1:] == state["groups"][1:]
            masks = regions(old["groups"][1:])
            images = [
                np.array(Image.open(io.BytesIO(arc.read(key + ".png")))) for arc in arcs
            ]
            results[key] = {
                "values": [score(x, masks) for x in images],
                "same_subjects": True,
                "outside_blocks": int(
                    masks[1].reshape(16, 16, 16, 16).all((1, 3)).sum()
                ),
                "changed_fraction": [
                    float((a != b).any(2).mean()) for a, b in itertools.pairwise(images)
                ],
                "parts": sum(len(g["parts"]) for g in programs[-1]["groups"]),
            }
        return results


def evaluate():
    jobs = list(tasks().items())
    rows = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part in pool.map(
            batch, [jobs[i : i + 10] for i in range(0, len(jobs), 10)]
        ):
            rows.update(part)
    assert len(rows) == len(jobs)
    report = {
        "fields": ["inside", "outside", "blank_outside"],
        "order": ["earlier", "mean", "sample"],
        "empty_inside": sum(r["values"][0][0] is None for r in rows.values()),
        "empty_outside": sum(not r["outside_blocks"] for r in rows.values()),
        "max_cells": max(r["parts"] for r in rows.values()),
    }
    print(report, flush=True)
    groups = defaultdict(lambda: defaultdict(list))
    for key, (kind, terms, seed) in jobs:
        groups[kind][seed if kind == "pair" else terms[0]].append(rows[key]["values"])
    for k, units in groups.items():
        data = np.array([np.nanmean(np.array(v, float), 0) for v in units.values()])
        assert np.isfinite(data).all()
        d = report[k] = {
            "units": len(units),
            "means": interval(data),
            "difference": interval(np.diff(data, axis=1)),
            "total_change": interval(data[:, 2] - data[:, 0]),
        }
        print(
            k,
            np.round(d["means"], 3)[:, :, 0],
            np.round(d["difference"], 3)[:, 1:],
            flush=True,
        )
    (ROOT / "regions.json").write_text(json.dumps(report, indent=1) + "\n")
    (ROOT / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")


def sheets():
    compare(
        "Surroundings   /   First six prompts in frozen order",
        [m.ROOT for m in MODELS],
        ["Earlier", "Predicted mean", "Sampled detail"],
        ROOT,
    )
    for old, new in itertools.pairwise(MODELS):
        results = {"fields": LABELS, "groups": collect(new.ROOT, old.ROOT)}
        (new.ROOT / "report.json").write_text(json.dumps(results, indent=1) + "\n")
        galleries(new.ROOT, old.ROOT)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    sheets()
    evaluate()
