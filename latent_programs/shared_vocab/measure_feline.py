"""Rebuild two signed edge-vote tables from manually marked RGB landmarks.

Each row gives two ear tips, two eyes, and the nose in unpadded input pixels.
No COCO geometry or category metadata is opened. Development backgrounds
can contain unlabeled cats so some negatives may be contaminated.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .feline import TABLE, G, P, S, detect, features, peak
from .generalize_study import image, splits


def coords(m):
    c = m[:2].mean(0) * 0.48 + m[2:4].mean(0) * 0.52
    delta = (m[1] - m[0]) + 1.15 * (m[3] - m[2])
    theta = np.arctan2(*delta[::-1])
    w = (
        0.66 * np.linalg.norm(m[1] - m[0]) / 0.69
        + 0.34 * np.linalg.norm(m[3] - m[2]) / 0.27
    )
    return c + [-w * 0.002, w * 0.18], w, theta


def coords2(m):
    tips = m[:2].mean(0)
    eyes = m[2:4].mean(0)
    theta = np.arctan2(*(m[1] - m[0] + 1.5 * (m[3] - m[2]))[::-1])
    w = (
        0.60 * np.linalg.norm(m[1] - m[0]) / 0.69
        + 0.25 * np.linalg.norm(m[3] - m[2]) / 0.27
        + 0.15 * np.linalg.norm(eyes - tips) / 0.4
    )
    c = tips * 0.38 + eyes * 0.62
    return c + [-np.sin(theta) * w * 0.12, np.cos(theta) * w * 0.12], w, theta


def sample(img, c, w, theta):
    y, x = np.mgrid[-P * 2 : S + P * 2, -P * 2 : S + P * 2].astype("f") - (S - P) / 2
    a, b = np.cos(theta) * w / S, np.sin(theta) * w / S
    crop = cv2.remap(
        img,
        (c[0] + a * x - b * y).astype("f"),
        (c[1] + b * x + a * y).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return features(crop)[2:-2, 2:-2]


def mirror(x):
    return x[:, ::-1, :][
        :, :, [0, 5, 4, 3, 2, 1, 12, 11, 10, 9, 8, 7, 6, 17, 16, 15, 14, 13]
    ]


def diff(patches, negs, reg=0.025):
    x = np.concatenate(
        [a[None] for r in patches for a in (r, mirror(r))], axis=0
    ).reshape(len(patches) * 2, -1)
    y = np.concatenate([a[None] for r in negs for a in (r, mirror(r))], axis=0).reshape(
        len(negs) * 2, -1
    )
    mat = (
        np.cov(y, rowvar=False)
        + np.cov(x, rowvar=False) * 0.1
        + np.eye(x.shape[1]) * reg
    )
    W = np.linalg.solve(mat, x.mean(0) - y.mean(0))
    return (W / np.linalg.norm(W)).astype("f").reshape((G, G, -1))


def build():
    cv2.setNumThreads(1)
    landmarks = {
        int(i): np.asarray(m)
        for i, m in json.loads(
            TABLE.with_name("cat_landmarks.json").read_bytes()
        ).items()
    }
    ds, original = splits()
    if set(landmarks) & set(original):
        raise ValueError("Original review cases cannot supply landmarks")

    def gray(uid):
        fresh = not (
            TABLE.parents[2] / f"cache/inverse_frames/{uid}-frame.rgb.png"
        ).exists()
        return cv2.cvtColor(image(uid, fresh), cv2.COLOR_RGB2GRAY)

    imgs = [
        gray(i) for i in ds["development"] if i not in original and i not in landmarks
    ]
    coarse_examples = []
    fine_examples = []
    for uid, m in landmarks.items():
        g = gray(uid)
        for convert, angles, radii, storage in [
            (coords, (-0.19, -0.10, 0, 0.10, 0.19), (0.9, 1, 1.10), coarse_examples),
            (coords2, (-0.09, 0, 0.09), (0.93, 1, 1.07), fine_examples),
        ]:
            center, size, angle = convert(m)
            for tilt in angles:
                for scale in radii:
                    storage.append(sample(g, center, size * scale, angle + tilt))
    rng = np.random.default_rng(13)
    neg = []
    for g in imgs[:210]:
        for _ in range(7):
            width = rng.uniform(25, 72)
            center = rng.uniform(0.2, 0.8, 2) * g.shape[1::-1]
            neg.append(sample(g, center, width, 0))
    # Repeated covariance solves contrast marks with high-scoring lookalikes.
    # The final mining pass fixes the initial center for the second table.
    for _ in range(4):
        coarse = diff(coarse_examples, neg, 0.018)
        seeds = []
        for g in imgs:
            best = detect(g, coarse)
            neg.extend(r[-1] for r in best[:2])
            seeds.append(best[0][1:4])
    fine = coarse
    neg = []
    for _ in range(4):
        neg.extend(
            peak(g, *seed, fine)[-1] for g, seed in zip(imgs, seeds, strict=True)
        )
        fine = diff(fine_examples, neg, 0.025)
    return {
        "units": 4096,
        "coarse": np.rint(coarse * 4096).astype(int).tolist(),
        "aligned": np.rint(fine * 4096).astype(int).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(), separators=(",", ":")) + "\n")
