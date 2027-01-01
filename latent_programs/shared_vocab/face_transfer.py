"""Test if flank geometry predicts a missing third in previously unseen RGB frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vocab_evidence.features import unpad

from .catalog import ROOT
from .face_study import photo
from .faces import divide

SIZE = 40
XY = np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T + 0.5
POLYGON = SIZE * np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])
N = 25


def dominant(strip):
    """Quantize a single division to signed orientation and rough position."""
    frame = cv2.resize(strip, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    lab[:, 0] *= 100 / 255
    gain, k, step, lower = divide(XY, lab, POLYGON, len(XY) // 8)
    if gain / len(XY) < 25:
        return 0
    bright = lab[lower, 0].mean() > lab[~lower, 0].mean()
    direction = (k + 2) // 4
    if direction == 4:
        direction, step, bright = 0, 32 - step, not bright
    return 1 + (2 * direction + int(bright)) * 3 + (step * 3 // 32)


def probe(frame):
    left, center, right = np.array_split(unpad(frame), 3, axis=1)
    return dominant(left), dominant(right), dominant(center)


def fit(rows):
    counts = np.zeros((N, N, N), dtype=int)
    np.add.at(counts, tuple(rows.T), 1)
    return counts


def predict(weights, left, right, strength=8):
    def smooth(hist, base):
        return (hist + strength * base) / (hist.sum(-1, keepdims=True) + strength)

    marginal = weights.sum((0, 1)) + 1.0
    base = np.broadcast_to(marginal / marginal.sum(), (len(left), N))
    a = smooth(weights.sum(1)[left], base)
    b = smooth(weights.sum(0)[right], base)
    pooled = (a + b) / 2
    return {
        "prior": base,
        "left": a,
        "right": b,
        "average": pooled,
        "pair": smooth(weights[left, right], pooled),
    }


def interval(delta):
    indices = np.random.default_rng(17).integers(0, len(delta), (5000, len(delta)))
    return np.percentile(delta[indices].mean(1), [2.5, 97.5]).tolist()


def evaluate(weights, test):
    left, right, target = test.T
    models = predict(weights, left, right)
    models["rotated_pair"] = predict(weights, np.roll(left, 1), np.roll(right, 1))[
        "pair"
    ]
    models["exchanged"] = predict(weights, right, left)["pair"]
    actual = np.arange(len(left)), target
    bits = {name: -np.log2(p[actual]) for name, p in models.items()}
    guess = {name: p.argmax(1) for name, p in models.items()}
    guess.update(copy_left=left, copy_right=right)
    hits = {key: (val == target).astype(float) for key, val in guess.items()}
    return {
        "photos": len(left),
        "flat_centers": int((target == 0).sum()),
        "exact": {k: float(v.mean()) for k, v in hits.items()},
        "bits": {k: float(v.mean()) for k, v in bits.items()},
        "paired_95pct_gain_in_bits": {
            k: interval(v - bits["pair"]) for k, v in bits.items() if k != "pair"
        },
        "paired_95pct_gain_in_accuracy": {
            k: interval(hits["pair"] - v) for k, v in hits.items() if k != "pair"
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    ids = json.loads((ROOT / "run/vocab_evidence/evaluation.json").read_bytes())
    train = ids["training_ids"]
    test = [r["uid"] for r in ids["test"]]
    assert not set(train).intersection(test)
    weights = fit(np.array([probe(photo(i)) for i in train]))
    rows = np.array([probe(photo(i)) for i in test])
    report = evaluate(weights, rows)
    print(report)
    output = {
        "training_photos": len(train),
        "scores": report,
        "counts": [
            [int(a), int(b), int(c), int(weights[a, b, c])]
            for a, b, c in zip(*np.nonzero(weights))
        ],
        "held_out": dict(zip(test, rows.tolist())),
    }
    args.out.write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
