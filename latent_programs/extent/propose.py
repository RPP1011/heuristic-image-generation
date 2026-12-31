"""Apply a bounded change in graph evidence using estimates of log gesture spread."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from affinity.features import describe as visual
from quality.data import targets
from recurrence.data import ROOT as PRIOR
from recurrence.features import features
from recurrence.propose import read
from recurrence.response import infer
from referents.data import CACHE as SOURCE
from referents.speech import cues
from seams.cut import refine

from .data import CACHE, ROOT
from .spread import describe, predict, repeats, teachers

METHODS = [
    "before_structure",
    "structure",
    "constant",
    "input",
    "exchanged",
    "estimated",
]
SPEC = targets()
WORDS = set(SPEC["words"]) | set(SPEC["lessons"])


def adjust(log_radius, fraction):
    # For a uniform disk, area = 2 pi E[distance from center squared].
    # Apply a single damped step of a log area penalty at the current solution.
    target = np.clip(2 * np.pi * np.exp(2 * log_radius), 0.004, 0.72)
    return np.clip(0.36 * np.log(target / max(fraction, 0.0001)), -0.60, 0.48)


def outline(image, field, x, event, cue, phase, uid=None):
    raw = describe(event, cue)
    y = predict(raw, event[0], phase, exclude=uid)
    alt = predict(raw, event[0], phase, exclude=uid, exchange=True)[-1]
    scales = np.array([y[0], y[1], alt, y[-1]])
    if uid is not None:
        scales = scales[-1:]

    def constrain(seed, r, unary, term, edges):
        score = unary + term
        baseline = refine(seed, r, score, edges)
        offsets = adjust(scales, float(baseline.mean()))
        rows = [] if uid is not None else [refine(seed, r, unary, edges), baseline]
        # refine multiplies the unary log evidence by 0.40.
        rows.extend(
            refine(seed, r, score + float(delta / 0.40), edges) for delta in offsets
        )
        return rows

    masks, _ = infer(
        image, field, x, event, cue, phase, train=uid is not None, constrain=constrain
    )
    return masks, scales


def photo(item):
    cv2.setNumThreads(1)
    uid, rows = item
    visits = list(cues(rows, WORDS))
    if not visits:
        return [], []
    image = cv2.imread(str(CACHE / (uid + ".png")))[:, :, ::-1].copy()
    x = features(image)
    field = visual(image)
    result = []
    estimates = []

    def phase(w):
        return "fit" if w in SPEC["words"] else "lessons"

    for event, cue in visits:
        word = event[0]
        masks, radii = outline(image, field, x, event, cue, phase(word))
        bits = np.stack(
            [
                cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
                for m in masks
            ]
        )
        result.append((uid, word, np.packbits(bits, axis=-1), radii))
    for w, values in repeats(rows, WORDS).items():
        forecasts = [predict(row, w, phase(w)).tolist() for row in values]
        estimates.append([uid, w, forecasts, teachers(values).tolist()])
    return result, estimates


def heldout():
    data = orjson.loads((CACHE / "test.json").read_bytes())
    results = []
    forecasts = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, (a, b) in enumerate(pool.map(photo, data.items(), chunksize=5)):
            results.extend(a)
            forecasts.extend(b)
            if (i + 1) % 400 == 0:
                print(i + 1, len(results), len(forecasts), flush=True)
    ids, names, fields, scales = zip(*results, strict=True)
    assert len(set(zip(ids, names, strict=True))) == len(ids)
    np.savez_compressed(
        ROOT / "proposals.npz",
        ids=ids,
        names=names,
        methods=METHODS,
        fields=fields,
        scales=scales,
    )
    (ROOT / "forecasts.json").write_text(
        json.dumps(forecasts, separators=(",", ":")) + "\n"
    )
    print(len(ids), len(set(ids)), len(set(names)), len(forecasts))


def training(item):
    cv2.setNumThreads(1)
    uid, words, phase = item
    entries = orjson.loads((SOURCE / "speech" / (uid + ".json")).read_bytes())
    rgb = read(uid, True)
    x = features(rgb)
    field = visual(rgb)
    seen = set()
    for event, cue in cues(entries, words):
        (mask,), _ = outline(rgb, field, x, event, cue, phase, uid)
        assert np.max(mask) >= 0.5
        np.save(CACHE / "support" / f"{uid}-{event[0]}.npy", mask)
        seen.add(event[0])
    assert seen == words
    return len(seen)


def train():
    (CACHE / "support").mkdir(parents=True, exist_ok=True)
    for phase, name in [("fit", "base"), ("lessons", "lessons")]:
        d = json.loads((PRIOR / (name + "-sources.json")).read_bytes())
        jobs = defaultdict(set)
        for word, modes in d.items():
            for row in modes:
                for uid in row["sources"]:
                    jobs[uid].add(word)
        with ProcessPoolExecutor(max_workers=3) as pool:
            todo = [(uid, w, phase) for uid, w in sorted(jobs.items())]
            print(
                name, len(todo), sum(pool.map(training, todo, chunksize=4)), flush=True
            )


if __name__ == "__main__":
    {"test": heldout, "train": train}[sys.argv[1]]()
