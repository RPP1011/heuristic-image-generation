"""Propose unnamed shapes bounded by edges. Experiments only, outside inference."""

from math import sqrt

import cv2
import numpy as np


def paths(gray):
    """Find both sides of a boundary. Short gaps can close at coarser scales."""
    height, width = gray.shape
    for level, (sigma, high, radius) in enumerate(
        (
            (0.65, 60, 1),
            (0.65, 120, 1),
            (1.15, 40, 2),
            (1.15, 85, 2),
            (1.8, 30, 3),
            (2.7, 25, 4),
        )
    ):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        edges = cv2.Canny(smooth, high * 0.4, high, L2gradient=True)
        k = 2 * radius + 1
        seal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, seal)
        for field in [joined, cv2.bitwise_not(joined)]:
            for c in cv2.findContours(
                field, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]:
                x, y, w, h = cv2.boundingRect(c)
                if min(w, h) < 4 or w * h < 28 or w * h > 0.93 * height * width:
                    continue
                area = cv2.contourArea(c)
                if area < 0.20 * w * h:
                    continue
                # Store the outer polygon, bounded by the same vertex budget
                # as a scene piece. Skip noisy paths that collapse too far.
                tol = max(0.8, 0.018 * sqrt(w * h))
                path = cv2.approxPolyDP(c, tol, True)
                while len(path) > 12:
                    tol *= 1.45
                    path = cv2.approxPolyDP(c, tol, True)
                if len(path) < 3 or cv2.contourArea(path) < 0.45 * area:
                    continue
                yield level, (x, y, w, h), path.reshape(-1, 2)


def propose(gray, limit=96):
    """Group nearly identical extents and prefer support at multiple scales."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or max(gray.shape) > 160:
        raise ValueError("Expected a grayscale uint8 working frame up to 160 pixels")
    candidates = list(paths(gray))
    if not candidates:
        return []
    boxes = np.array([b for _, b, _ in candidates], dtype=np.float32)
    area = boxes[:, 2] * boxes[:, 3]
    upper = boxes[:, :2] + boxes[:, 2:]
    overlaps = np.maximum(
        0,
        np.minimum(upper[:, None], upper)
        - np.maximum(boxes[:, None, :2], boxes[:, :2]),
    )
    intersection = overlaps[..., 0] * overlaps[..., 1]
    similar = intersection >= 0.72 * (area[:, None] + area - intersection)
    levels = np.array([k for k, _, _ in candidates])
    votes = sum(np.any(similar[:, levels == k], axis=1) for k in range(6))
    rank = votes + 0.17 * np.log(area)
    seen = np.zeros(len(candidates), bool)
    found = []
    for i in np.argsort(-rank, kind="stable"):
        if len(found) >= limit:
            break
        if seen[i]:
            continue
        level, _, p = candidates[i]
        found.append((int(votes[i]), level, p.astype(float) + 0.5))
        seen |= similar[i]
    return found


def scan(task):
    from .generalize_study import image

    uid, fresh = task
    gray = cv2.cvtColor(image(uid, fresh), cv2.COLOR_RGB2GRAY)
    # Store integer pixel indices. Convert back to centers before encoding.
    return [
        uid,
        gray.shape[1::-1],
        [[v, k, (p - 0.5).astype(int).ravel().tolist()] for v, k, p in propose(gray)],
    ]


if __name__ == "__main__":
    import argparse
    import json
    from multiprocessing import Pool
    from pathlib import Path

    from .label_targets import inventory

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    groups, _ = inventory()
    todo = [
        (uid, k in ("additional", "confirmation", "extension"))
        for k, ids in groups.items()
        for uid in ids
    ]
    with (
        Pool(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool,
        args.destination.open("w") as f,
    ):
        for record in pool.imap(scan, todo, chunksize=8):
            print(json.dumps(record, separators=(",", ":")), file=f)
