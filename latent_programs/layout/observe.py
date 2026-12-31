"""Measure pairs in the original training split from points and inferred outlines."""

import itertools
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from affinity.features import describe
from contours.support import preview, trace
from quality.data import CACHE as PHOTOS
from quality.data import targets
from referents.data import CACHE as SOURCE
from referents.data import OUT as FIT
from referents.speech import cues
from referents.support import predict

from .data import ROOT


def describe_region(mask, event):
    y, x = np.nonzero(mask >= 0.5)
    assert len(x)
    height, width = mask.shape
    extent = np.array([np.ptp(x) + 1, np.ptp(y) + 1]) / [width, height]
    center = (np.array([x.mean(), y.mean()]) + 0.5) / [width, height]
    fraction = len(x) / mask.size
    p, w = trace(event, "fit")
    d = p - w @ p
    cov = d.T @ (d * w[:, None]) + np.eye(2) / 128**2
    # RMS ellipse for a uniform filled oval. The smoothing floor is one
    # preview pixel on the longer side, expressed in frame coordinates.
    ellipse = min(1.0, 4 * np.pi * np.sqrt(np.linalg.det(cov)))
    log_area = 0.5 * np.log2(ellipse * fraction)
    return log_area, np.sqrt(fraction), center, extent


def pairs(item):
    uid, words = item
    cv2.setNumThreads(1)
    rows = orjson.loads((SOURCE / "speech" / (uid + ".json")).read_bytes())
    image = preview(cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy())
    field = None
    objects = {}
    for event, cue in cues(rows, words):
        word = event[0]
        path = SOURCE / "support" / f"{uid}-{word}.npy"
        if path.exists():
            mask = np.load(path)
        else:
            if field is None:
                field = describe(image)
            mask = predict(image, event, cue, "fit", field=field, training=True)[0]
        objects[word] = describe_region(mask, event)
    assert set(objects) == words
    found = []
    for a, b in itertools.combinations(sorted(objects), 2):
        l1, r1, c1, e1 = objects[a]
        l2, r2, c2, e2 = objects[b]
        delta = c1 - c2
        axis = int(np.argmax(abs(delta)))
        if abs(delta[axis]) < 1 / 12:
            continue
        midpoint = (c1 + c2) * 0.5
        gap = abs(delta[axis]) / (0.5 * (e1 + e2)[axis])
        # The signed transverse displacement flips with word order.
        found.append(
            [
                a,
                b,
                axis,
                float(l1 - l2),
                float(r1 + r2),
                float(gap),
                float(delta[1 - axis]),
                *midpoint.tolist(),
            ]
        )
    return uid, found


def run():
    groups = defaultdict(set)
    spec = targets()
    d = json.loads((FIT / "fit-mentions.json").read_text())
    assert set(d) == set(spec["words"])
    for w, images in d.items():
        for uid in images:
            groups[uid].add(w)
    assert set(groups) <= set(spec["train"])
    jobs = [(uid, ws) for uid, ws in sorted(groups.items()) if len(ws) >= 2]
    held = {tuple(sorted([a, b])) for a, _, b, _ in spec["pairs"]}
    assert all(
        held.isdisjoint(itertools.combinations(sorted(ws), 2)) for uid, ws in jobs
    )
    print("co-mentions", len(jobs), sum(len(ws) for _, ws in jobs), flush=True)
    observations = []
    counts = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, (uid, rows) in enumerate(pool.map(pairs, jobs, chunksize=6)):
            counts[uid] = len(rows)
            for a, b, axis, *vals in rows:
                observations.append(
                    [a, b, axis, *np.round(vals, 6).tolist(), round(1 / len(rows), 8)]
                )
            if (i + 1) % 200 == 0:
                print(i + 1, len(observations), flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    # Integer-word indices only on the worker. No image, label, caption or ID.
    words = sorted(d)
    (ROOT / "words.json").write_text(json.dumps(words) + "\n")
    encoded = [
        [
            words.index(a),
            words.index(b),
            k,
            *np.rint(np.array(v) * 4096).astype(int).tolist(),
        ]
        for a, b, k, *v in observations
    ]
    from framing.generate import radii

    moments = {"prior": [radii()[w] for w in words], "pairs": encoded}
    (ROOT / "measurements.json").write_text(
        json.dumps(moments, separators=(",", ":")) + "\n"
    )
    pairs_seen = sorted({(a, b) for a, b, k, *rest in observations})
    (ROOT / "terms.json").write_text(
        json.dumps({"words": words, "seen": pairs_seen}, indent=1) + "\n"
    )
    print("used", sum(v > 0 for v in counts.values()), len(encoded), len(pairs_seen))


if __name__ == "__main__":
    run()
