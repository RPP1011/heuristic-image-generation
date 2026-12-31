"""Paired comparison against the previous method. Keep every prompt and seed."""

import json

import cv2
import numpy as np

from affinity import generate as previous
from contours.report import silhouettes
from discovery.hidden import interval
from quality.generate import ROOT as REFERENCE
from quality.report import LABELS, collect, galleries

from .generate import ROOT, plan


def sources(phase):
    old, new = [
        json.loads((dir / (phase + "-sources.json")).read_text())
        for dir in (previous.ROOT, ROOT)
    ]
    assert set(old) == set(new)
    data = {}
    for term in old:
        a, b = old[term], new[term]
        counts = []
        for u, v in zip(a, b, strict=True):
            counts.append(
                [
                    u["sources"][0] == v["sources"][0],
                    len(set(u["sources"]) & set(v["sources"])),
                    u["sources"] == v["sources"],
                ]
            )
        data[term] = np.mean(counts, axis=0).tolist()
    return {
        "labels": ["same_anchor", "shared_sources", "identical_order"],
        "by_word": data,
        "mean": interval(np.asarray(list(data.values()))),
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    report = {
        "sources": {phase: sources(phase) for phase in ["base", "lessons"]},
        "silhouettes": silhouettes((previous.plan, plan)),
        "fields": LABELS,
        "groups": collect(ROOT, previous.ROOT),
        "coco_validation": interval(np.load(REFERENCE / "validation.npz")["features"]),
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    galleries(ROOT, previous.ROOT)
