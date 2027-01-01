"""Generic object proposals from RGB border contrast and closed contours.

Outputs are foreground hypotheses. No catalog, class predictions, image IDs
or fitted labels participate in the segmentation.
"""

import cv2
import numpy as np

from .features import unpad


def _gmm(samples):
    # Five equally populated bands along the most variable color direction.
    # Initializing GrabCut directly keeps proposals independent of OpenCV's RNG.
    x = samples.astype(np.float64)
    _, v = np.linalg.eigh(np.cov(x, rowvar=False))
    buckets = np.array_split(x[(x @ v[:, -1]).argsort()], 5)
    return np.concatenate(
        [
            [len(b) / len(x) for b in buckets],
            np.array([b.mean(0) for b in buckets]).ravel(),
            np.array([np.cov(b, rowvar=False) + 8 * np.eye(3) for b in buckets]).ravel(),
        ]
    )[None, :]


def _signals(x):
    h, w = x.shape[:2]
    y, u = np.mgrid[:h, :w]
    margin = np.minimum.reduce([y, u, h - 1 - y, w - 1 - u])
    center = np.exp(-1.6 * ((u / w - 0.5) ** 2 + (y / h - 0.5) ** 2))
    lab = cv2.cvtColor(cv2.GaussianBlur(x, (5, 5), 1.0), cv2.COLOR_RGB2Lab)
    # Color distance to near neighbors along the border.
    rim = lab[margin <= 2]
    samples = rim[np.linspace(0, len(rim) - 1, 96, dtype=int)].astype("f")
    distance, _ = cv2.batchDistance(lab.reshape(-1, 3).astype("f"), samples, cv2.CV_32F, K=3)
    contrast = distance.mean(1).reshape(h, w)
    # Accumulate regions separated from the boundary by persistent edges.
    edge = (cv2.dilate(lab, None) - cv2.erode(lab, None)).max(2)
    enclosed = np.zeros((h, w), np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for t in (8, 15, 25, 40, 60, 90):
        barrier = cv2.morphologyEx((edge > t).astype("uint8"), cv2.MORPH_CLOSE, kernel)
        n, ids = cv2.connectedComponents(1 - barrier, connectivity=4)
        inner = np.ones(n, np.uint8)
        inner[ids[margin == 0]] = 0
        enclosed += inner[ids]
    enclosed = cv2.GaussianBlur(enclosed, (0, 0), 1.3)
    score = (np.minimum(contrast, 90) + enclosed * 11) * center
    return score, center, margin, edge


def masks(rgb_uint8):
    """Return up to three salience-ranked boolean masks in original coordinates."""
    raw = unpad(rgb_uint8)
    H, W = raw.shape[:2]
    if min(H, W) < 12 or np.max(np.ptp(raw, axis=(0, 1))) < 10:
        return []
    scale = min(1.0, 144 / max(H, W))
    h, w = round(H * scale), round(W * scale)
    if min(h, w) < 12:
        return []
    x = cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA)
    score, center, margin, edge = _signals(x)
    if score.max() < 8:
        return []
    t, _ = cv2.threshold(score.astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
    initial = score > max(6, t)
    # Compare direct thresholding with two independent graph cuts.
    proposals = [initial]
    for seed in [initial, center > 0.76]:
        seed = seed & (margin > 0)
        if min(seed.sum(), (~seed).sum()) < 18:
            continue
        result = np.where(seed, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        result[margin == 0] = cv2.GC_BGD
        cv2.grabCut(x, result, None, _gmm(x[~seed]), _gmm(x[seed]), 2, cv2.GC_EVAL)
        proposals.append((result & 1) > 0)
    candidates = []
    for index, foreground in enumerate(proposals):
        closed = cv2.morphologyEx(foreground.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA] / (h * w)
            if not 0.012 <= area <= 0.78 or min(stats[i, 2:4]) < 5:
                continue
            candidate = labels == i
            contact = np.count_nonzero(candidate & (margin <= 1)) / (h + w)
            # A compact region with a strong outer contour is better evidence
            # than tiny patches of texture or a fragment of a larger object.
            fg = candidate.astype(np.uint8)
            rim = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
            boundary = np.minimum(edge[rim], 110).mean()
            compact = (np.sqrt(candidate.sum()) / (rim.sum() + 1)) ** 0.35
            confidence = (score[candidate].mean() - score[~candidate].mean()) * area**0.59 / (1 + contact * 2)
            confidence *= compact * (40 + boundary) * (1 if index else 0.78)
            if confidence > 0:
                candidates.append((confidence, candidate))
    keep = []
    for _, candidate in sorted(candidates, key=lambda pair: -pair[0]):
        if any((candidate & prev).sum() > 0.72 * (candidate | prev).sum() for prev in keep):
            continue
        keep.append(candidate)
        if len(keep) == 3:
            break
    y = x0 = 0
    if raw.shape != rgb_uint8.shape:
        # Invert the exact legacy export padding, even for odd-sized images.
        nonpad = np.any(rgb_uint8 != [241, 237, 222], axis=-1)
        y, x0 = np.flatnonzero(nonpad.any(1))[0], np.flatnonzero(nonpad.any(0))[0]
    out = []
    for candidate in keep:
        mask = np.zeros(rgb_uint8.shape[:2], bool)
        mask[y : y + H, x0 : x0 + W] = cv2.resize(
            candidate.astype("uint8"), (W, H), interpolation=cv2.INTER_NEAREST
        )
        out.append(mask)
    return out
