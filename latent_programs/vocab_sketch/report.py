"""Check the stored 84-way vocabulary against centered held-out sketches."""

import json
import subprocess
from hashlib import sha256

import numpy as np

from partfirst.checks import frame
from partfirst.fetch import CACHE as OLD_CACHE
from partfirst.plates import render_sheet
from partfirst.score import WORDS as OLD_WORDS
from partfirst.score import classify, features, grade, sketch

from .fetch import CACHE, OUT, WORDS


def reader(images, gallery):
    vector = np.array([features(frame(im)) for im in images.reshape(-1, 128, 128)])
    scores = classify(vector, gallery)
    targets = np.repeat(np.arange(len(OLD_WORDS), len(OLD_WORDS + WORDS)), 5)
    quality, ranks = grade(scores, targets)
    records = {}
    for i, word in enumerate(WORDS):
        start = i * 5
        records[word] = [
            {"rank": float(ranks[j]), "top": (OLD_WORDS + WORDS)[scores[j].argmax()]}
            for j in range(start, start + 5)
        ]
    credit = quality.reshape(len(WORDS), 5, 2)
    return {
        "neutral_top1_top5": credit[:, 0].mean(0).round(5).tolist(),
        "mixed_top1_top5": credit[:, 1:].mean((0, 1)).round(5).tolist(),
        "predictions": records,
    }, credit


def main():
    stats = json.loads((OUT / "storage.json").read_text())
    assert sha256((OUT / "bank.bin").read_bytes()).hexdigest() == stats["sha256"]
    subprocess.run(["node", "vocab_sketch/draw.mjs"], check=True)
    current = np.fromfile(CACHE / "renders.gray", dtype="u1").reshape(
        len(WORDS), 5, 128, 128
    )
    initial = np.fromfile(CACHE / "initial.gray", dtype="u1").reshape(current.shape)
    render_sheet(current[:, 0], WORDS, 5).save(OUT / "neutral.png")
    for i in [0, 1]:
        labels = [
            f"{name} / {j}" for name in WORDS[i * 10 : i * 10 + 10] for j in range(5)
        ]
        render_sheet(
            current[i * 10 : i * 10 + 10].reshape(-1, 128, 128), labels, 5
        ).save(OUT / f"poses{i + 1}.png")
    render_sheet(initial[:, 0], WORDS, 5).save(OUT / "initial.png")
    holdout = {
        **json.loads((OLD_CACHE / "test.json").read_text()),
        **json.loads((CACHE / "test.json").read_text()),
    }
    gallery = np.array(
        [
            [features(frame(sketch(d))) for d in holdout[name]]
            for name in OLD_WORDS + WORDS
        ]
    )
    assert gallery.shape[:2] == (84, 48)
    before, base = reader(initial, gallery)
    after, final = reader(current, gallery)
    delta = (final[:, 1:, 0] - base[:, 1:, 0]).mean(1)
    draws = np.random.default_rng(1729).integers(
        0, len(delta), size=(10000, len(delta))
    )
    report = {
        "bank_sha256": stats["sha256"],
        "gallery_subjects": len(gallery),
        "gallery_drawings_per_subject": 48,
        "initial": before,
        "expanded": after,
        "mixed_top1_difference": round(float(delta.mean()), 6),
        "paired_ci95": np.percentile(delta[draws].mean(1), [2.5, 97.5])
        .round(7)
        .tolist(),
    }
    (OUT / "readout.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Initial", before["neutral_top1_top5"], before["mixed_top1_top5"])
    print("Final", after["neutral_top1_top5"], after["mixed_top1_top5"])
    print("Mixed delta", report["mixed_top1_difference"], report["paired_ci95"])
    for word, rows in after["predictions"].items():
        print(word, [r["top"] for r in rows])


if __name__ == "__main__":
    main()
