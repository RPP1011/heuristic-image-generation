"""Fixed, symmetric sketch readout. See READOUT.md for comparisons and controls."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from partfirst.checks import frame
from partfirst.fetch import CACHE, DEVELOPMENT
from partfirst.score import (
    BOOTSTRAPS,
    SEED,
    SHOTS,
    WORDS,
    K,
    classify,
    features,
    grade,
    rounded,
    sketch,
    summarize,
)

RENDERS = Path("cache/posebank/renders.npz")
REPORT = Path("run/posebank/readout.json")
N = len(WORDS)
POSES = 4


def human_vectors(path):
    data = json.loads(path.read_text())
    if set(data) != set(WORDS) or any(len(row) != SHOTS for row in data.values()):
        raise ValueError(f"Expected {SHOTS} sketches per noun in {path}")
    return np.stack([[features(frame(sketch(d))) for d in data[w]] for w in WORDS])


def render_vectors(archive):
    if archive["words"].tolist() != WORDS:
        raise ValueError("Expected the frozen vocabulary in its original order")
    for name, extra in (
        ("original", ()),
        ("bank", (POSES + 1,)),
        ("scrambled", (POSES,)),
    ):
        rasters = archive[name]
        if rasters.shape != (N, *extra, 128, 128) or rasters.dtype != np.uint8:
            raise ValueError(f"Unexpected raster shape or dtype for {name}")
        vectors = np.stack(
            [features(frame(im)) for im in rasters.reshape(-1, 128, 128)]
        )
        yield vectors.reshape(N, -1, vectors.shape[-1])


def read(vectors, gallery):
    """Preserve the noun and setting dimensions, grading only after classification."""
    nouns, settings, width = vectors.shape
    scores = classify(vectors.reshape(-1, width), gallery)
    credit, ranks = grade(scores, np.arange(nouns).repeat(settings))
    return (
        credit.reshape(nouns, settings, 2),
        ranks.reshape(nouns, settings),
        scores.reshape(nouns, settings, -1),
    )


def render_results(vectors, gallery):
    credit, ranks, scores = read(vectors, gallery)
    order = np.argsort(-scores, axis=2, kind="stable")[:, :, :5]
    records = [
        [
            {
                "hit": bool(top1 == 1),
                "top1": rounded(top1),
                "top5": rounded(top5),
                "rank": float(ranks[i, j]),
                "target_score": rounded(scores[i, j, i]),
                "predictions": [WORDS[k] for k in order[i, j]],
            }
            for j, (top1, top5) in enumerate(row)
        ]
        for i, row in enumerate(credit)
    ]
    return credit, records


def evaluate(archive, fit, gallery):
    original, bank, scrambled = render_vectors(archive)
    base, base_rows = render_results(original, gallery)
    pose, pose_rows = render_results(bank, gallery)
    random, random_rows = render_results(scrambled, gallery)
    real = read(fit, gallery)[0].mean(axis=1)
    credits = {
        "chance": np.tile(np.array([1, 5]) / N, (N, 1)),
        "real": real,
        "original": base[:, 0],
        "neutral": pose[:, 0],
        "scrambled": random.mean(axis=1),
        "mixed": pose[:, 1:].mean(axis=1),
    }
    per_word = {
        w: {
            "original": base_rows[i][0],
            "bank": pose_rows[i],
            "scrambled": random_rows[i],
            "real": {"top1": rounded(real[i, 0]), "top5": rounded(real[i, 1])},
        }
        for i, w in enumerate(WORDS)
    }
    rng = np.random.default_rng(SEED)
    dev, fresh = np.split(np.arange(N), [len(DEVELOPMENT)])
    splits = {
        "development": summarize(credits, dev, rng),
        "fresh": summarize(credits, fresh, rng),
    }
    return {
        "candidates": N,
        "shots": SHOTS,
        "nearest": K,
        "settings": POSES,
        "bootstrap_draws": BOOTSTRAPS,
        "bootstrap_seed": SEED,
        "splits": splits,
        "per_word": per_word,
    }


def run():
    cv2.setNumThreads(1)
    train, test = CACHE / "train.json", CACHE / "test.json"
    paths = (train, test, RENDERS)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(RENDERS, allow_pickle=False) as archive:
        result = evaluate(archive, human_vectors(train), human_vectors(test))
    result["input_sha256"] = hashes
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    for name, split in result["splits"].items():
        print(
            name,
            "top1",
            {k: v["top1"]["estimate"] for k, v in split["methods"].items()},
        )
        gap = next(
            p
            for p in split["pairs"]
            if (p["left"], p["right"]) == ("mixed", "scrambled")
        )
        print(name, "mixed minus scrambled", gap["left_minus_right"]["top1"])


if __name__ == "__main__":
    run()
