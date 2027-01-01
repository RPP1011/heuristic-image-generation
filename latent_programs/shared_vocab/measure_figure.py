"""Rebuild the secondary figure votes from local photographs and visual marks."""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from . import figure_shape, gait_shape
from .catalog import ROOT
from .generalize_study import image
from .measure_near import rules
from .observe import read_image
from .profile_shape import HERE


def vote(x, y, d, scale, heads, areas):
    """An explicit head check takes precedence over approximate torso support."""
    for a, b, c, label in heads:
        if abs(x - a) + abs(y - b) + abs(d - c) < 0.001:
            if label == "?":
                return None
            return (1, 2) if label else (-1, 1)
    sx, sy = scale
    nearby = False
    for left, top, right, bottom in areas:
        u, w, h = (x - left * sx) / d, (right - left) * sx / d, (bottom - top) * sy / d
        dy = (y - top * sy) / d
        if not (-1 < u < w + 1 and -0.9 < dy < h + 1):
            continue
        nearby = True
        if (
            0.12 <= dy <= 1.01
            and 0.23 <= u <= w - 0.23
            and abs(u - 0.5 * w) < 0.85
            and 1.28 <= w <= 4.7
            and 2.3 < h < 9.2
        ):
            return 1, 1
    # An unmarked background is weak evidence. Never use a near miss as a negative.
    return None if nearby else (-1, 0.105)


def observe(task):
    uid, heads, areas = task
    path = ROOT / f"cache/contours/{uid}.jpg"
    small = image(uid, path.exists())
    source = read_image(path) if path.exists() else small
    g = gait_shape.luminance(source)
    peaks = gait_shape.scan(g, minimum=1.95)
    if not len(peaks):
        return []
    features = figure_shape.features(
        peaks, gait_shape.describe(g, peaks), figure_shape.describe(g, peaks)
    )
    scale = np.asarray(g.shape[::-1]) / small.shape[1::-1]
    rows = []
    for peak, features_row in zip(peaks, features, strict=True):
        target = vote(*peak[1:4], scale, heads, areas)
        if target:
            rows.append((features_row, *target))
    return rows


def tasks():
    def read(name):
        return json.loads((HERE / f"{name}.json").read_bytes())

    heads = defaultdict(list)
    for batch in read("gait_marks"):
        for key, entries in batch.items():
            heads[key].extend(entries)
    boxes = read("near_marks") | read("census_marks")["boxes"]
    for uid in read("figure_fit"):
        yield uid, heads[str(uid)], boxes.get(str(uid), [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    cv.setNumThreads(1)
    with Pool(args.jobs) as pool:
        samples = [
            row for result in pool.imap(observe, tasks(), chunksize=5) for row in result
        ]
    args.output.write_text(json.dumps(rules(samples)))


if __name__ == "__main__":
    main()
