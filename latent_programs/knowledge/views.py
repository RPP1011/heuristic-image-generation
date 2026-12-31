"""RGB transfer diagnostic on the existing eight uCO3D preview sequences."""

import json

import cv2
import numpy as np

from codec import encode
from motion.match import displacement
from motion.real import ROOT as VIDEO

from .model import Knowledge, losses, query
from .render import visual_codes
from .study import OUT


def forecast(frames, book):
    # Access only the two source frames. Trace endpoints at the second
    # back to the first and extrapolate one equal time interval ahead.
    a, b = frames
    y, x = np.indices((8, 8)) * 4 + 2
    xy = np.column_stack([x.ravel(), y.ravel()])
    u = xy * 4 + 2
    delta = displacement(a, b)[u[:, 1], u[:, 0]]
    dest = np.floor((u + delta) / 4).clip(0, 31).astype(int)
    latest = visual_codes(encode(b[None], book)[0])
    fields = np.stack([z[xy[:, 1], xy[:, 0]] for z in latest.values()], axis=1)
    return fields, dest


def candidates(m):
    keys = m.tables["place"][0]
    active = keys.keys[keys.data.sum(1) >= 5]
    words = np.array(list(m.words))[active]
    events = [query(w) for w in words]
    ratios = {
        f: np.log2(m.batch(f, events) / m.priors[f])
        for f in ("place", "color", "detail")
    }
    return words, ratios


def score_clip(m, images, book, words, ratios):
    results = []
    for t in (2, 5, 8, 11):
        z, dest = forecast(images[t - 2 : t], book)
        scores = sum(evidence[:, z[:, j]] for j, evidence in enumerate(ratios.values()))
        inferred = words[np.argmax(scores, axis=0)]
        # The source term and the destination are fixed before opening the query.
        target = visual_codes(encode(images[t : t + 1], book)[0])
        for method, tokens in (
            ("anonymous", inferred),
            ("hidden", ["<none>"] * len(z)),
            ("permuted", np.roll(inferred, len(z) // 2)),
        ):
            events = [
                query(str(w), history=tuple(row) + (-1, -1))
                for row, w in zip(z.tolist(), tokens)
            ]
            for f in ("color", "detail"):
                y = target[f][dest[:, 1], dest[:, 0]]
                results.append((method, f, float(losses(m.batch(f, events), y).mean())))
    return {
        f: {
            k: float(
                np.mean(
                    [v for method, field, v in results if method == k and field == f]
                )
            )
            for k in ("anonymous", "hidden", "permuted")
        }
        for f in ("color", "detail")
    }


def main():
    cv2.setNumThreads(1)
    model = Knowledge.load(OUT / "memory.npz")
    words, weights = candidates(model)
    book = np.load("run/book.npy")
    with np.load(VIDEO / "real.npz") as data:
        scenes = {
            str(k): score_clip(model, images, book, words, weights)
            for k, images in zip(data["ids"], data["rgb"])
        }
        hashes = data["sha256"].tolist()
    report = {
        "source_sha256": hashes,
        "terms": len(words),
        "cases": scenes,
        "means": {},
    }
    for f in ("color", "detail"):
        report["means"][f] = {
            k: float(np.mean([s[f][k] for s in scenes.values()]))
            for k in ("anonymous", "hidden", "permuted")
        }
    (OUT / "views.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["means"])


if __name__ == "__main__":
    main()
