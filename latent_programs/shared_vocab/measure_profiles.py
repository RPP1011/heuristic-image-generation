"""Estimate shape votes from manually marked RGB images, without class metadata."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .generalize_study import image
from .profile_shape import CX, CY, GRID, HERE, STEPS, candidates, field


def extract(gray, x, y, d):
    u = np.arange(-4, GRID * 2 + 4, dtype="f") / 2
    xx, yy = np.meshgrid(x + (u - CX) * d / STEPS, y + (u - CY) * d / STEPS)
    crop = cv2.remap(
        gray,
        xx.astype("f"),
        yy.astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    f = field(crop)[2:-2, 2:-2]
    f[
        ((xx < 0) | (yy < 0) | (xx >= gray.shape[1]) | (yy >= gray.shape[0]))[
            4:-4:2, 4:-4:2
        ]
    ] = 0
    return f


def pair(patches):
    a = np.stack(patches)
    b = a[:, :, ::-1, :][:, :, :, [0, 5, 4, 3, 2, 1, 6, 7]]
    b[:, :, :, 6] *= -1
    return np.concatenate([a, b]).reshape(len(a) * 2, -1)


def solve(positive, negative):
    p, n = pair(positive), pair(negative)
    covariance = np.cov(n, rowvar=False) + 0.4 * np.cov(p, rowvar=False)
    weight = np.linalg.solve(
        covariance + np.eye(n.shape[1]) * 0.075, p.mean(0) - n.mean(0)
    )
    return (weight / np.linalg.norm(weight)).astype("f").reshape(GRID, GRID, -1)


def measure():
    marks = json.loads((HERE / "shoulder_marks.json").read_bytes())
    rng = np.random.default_rng(51)
    images = [
        (cv2.cvtColor(image(int(uid), False), cv2.COLOR_RGB2GRAY), points)
        for uid, points in marks.items()
    ]
    coarse, noise = [], []
    for gray, points in images:
        for x, y, d in points:
            for s in [0.9, 1, 1.12]:
                coarse.append(extract(gray, x, y, d * s))
        if not points:
            for _ in range(6):
                x, y = rng.uniform(0.05, 0.95, 2) * gray.shape[1::-1]
                noise.append(extract(gray, x, y, rng.uniform(7, 40)))
    first = solve(coarse, noise)
    pos, neg = [], []
    for iteration in range(4):
        print("round", iteration, flush=True)
        for gray, points in images:
            for _, x, y, d, patch in candidates(gray, first, limit=6):
                if any(
                    np.hypot(x - u, y - v) < 0.32 * w and 0.68 < d / w < 1.44
                    for u, v, w in points
                ):
                    pos.append(patch)
                elif not points:
                    neg.append(patch)
        print(len(pos), len(neg), flush=True)
        second = solve(pos + coarse, neg + noise[:500])
        if not iteration:
            original = first
        first = second
    return {
        "units": 4096,
        "votes": [np.rint(4096 * w).astype(int).tolist() for w in [original, second]],
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(), separators=(",", ":")) + "\n")
