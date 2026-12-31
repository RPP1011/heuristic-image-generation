"""Replay the opacity computation for the positive and negative illustrations."""

import json

import cv2
import numpy as np

from claims import generate
from claims.fit import observe
from consensus.fusion import SHAPE, registered, silhouette

from .scene import ROOT
from .support import CASES, meta


def quantize(alpha):
    return np.rint(alpha.reshape(48, 4, 48, 4).mean((1, 3)) * 31).astype("u1")


def iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def run():
    cv2.setNumThreads(1)
    sources = json.loads((generate.ROOT / "base-sources.json").read_bytes())
    rows = {}
    fields = {}
    for w in CASES:
        for j in sorted({0, *[d["index"] for d in meta(w)]}):
            rec = sources[w][j]
            group = [
                (observe((uid, (w, 0))), flip)
                for uid, flip in zip(rec["sources"], rec["mirror"], strict=True)
            ]
            _, s, _ = registered(group)
            actual = quantize(silhouette(s))
            assert np.array_equal(actual, generate.vocabulary()[w][j][0][..., 7])
            balanced = quantize(np.clip(0.5 + np.tanh(s / 4.5).mean(0) * 1.45, 0, 1))
            key = w + "-" + str(j)
            a = actual >= 16
            masks = [f >= 0 for f in s]
            fields[key] = np.stack(
                [
                    *[(m * 255).astype("u1") for m in masks],
                    *[
                        (m.repeat(4, 0).repeat(4, 1) * 255).astype("u1")
                        for m in (a, balanced >= 16)
                    ],
                ]
            )
            up = a.repeat(4, 0).repeat(4, 1)
            rows[key] = {
                "sources": rec["sources"],
                "weights": SHAPE.tolist(),
                "areas": [int(a.sum()), int((balanced >= 16).sum())],
                "agreements": [iou(up, m) for m in masks],
                "balanced_iou": iou(a, balanced >= 16),
            }
            print(key, rows[key], flush=True)
    np.savez_compressed(ROOT / "shapes.npz", **fields)
    (ROOT / "shapes.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    run()
