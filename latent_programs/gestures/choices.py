"""Explain a single timed gesture by competing intervals and spatial scales."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from contours.support import partition, path_shape, trace

PATHS = ["whole", "middle", "early", "late", "dwell"]
SCALES = [1.0, 0.66]
LABELS = [f"{p}_{s}" for p in PATHS for s in SCALES]
METHODS = ["affinity", "stroke", "scale", "uniform", "middle", "reverse", "learned"]
COLUMNS = [
    "area",
    "sqrt_area",
    "area_over_path",
    "center_distance",
    "inside_frame",
    "compactness",
    "boundary",
    "surround_contrast",
    "texture",
    "center_bias",
    "covered",
    "near",
    "coverage_over_radius",
    "core",
    "early",
    "late",
    "dwell",
    "other_speech",
    "coverage_minus_other",
    "boundary_x_coverage",
    "prior_agreement",
    "area_x_spread",
    "small",
    "interior_coverage",
]


def normalize(a):
    return a / a.sum()


def slices(xy, w):
    # Cumulative relevance tracks order independently of the sampling rate.
    u = np.cumsum(w) - 0.5 * w
    rw = [w]
    for peak in (0.5, 0.20, 0.80):
        rw.append(normalize(w * (np.exp(-0.5 * ((u - peak) / 0.172) ** 2) + 1e-6)))
    # Pause and reversal in the same neighborhood, robust to passing sweeps.
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    span = np.maximum(0.038, np.sqrt(w @ (d**2) @ w) * 0.32)
    density = np.exp(-0.5 * (d / span) ** 2) @ w
    rw.append(normalize(w * (0.02 + density) ** 2))
    return np.stack(rw)


def hypotheses(image, xy, weights):
    h, w = image.shape[:2]
    for i, mass in enumerate(weights):
        # The hull must also forget the tails when fitting a partial stroke.
        keep = mass >= 0.04 * mass.max() if i else np.ones(len(mass), bool)
        p, q = xy[keep], normalize(mass[keep]) if i else mass
        center, axes, r, prior = path_shape(p, q, (h, w))
        for scale in SCALES:
            seed = (
                prior
                if scale == 1
                else np.minimum(prior, np.clip(1.65 - r / scale, 0, 1))
            )
            mask = partition(image, center, axes * scale, r / scale, seed)
            if not (mask >= 0.5).any():
                mask = np.clip(1.45 - r, 0, 1).astype("f")
            yield mask


def evidence(image, event):
    h, w = image.shape[:2]
    pts, weights = trace(event, "fit")
    mass = slices(pts, weights)
    candidates = np.stack(list(hypotheses(image, pts, mass))).astype("f")
    x, y = (pts * [w, h]).astype(int).T
    _, _, _, a, b, all_pts = event
    dt = abs(all_pts[:, 0] - (a + b) / 2)
    away = all_pts[(dt > 1650) & (dt < 6100), 1:3]
    outside = len(away) > 0
    if outside:
        ox, oy = (away * [w, h]).astype(int).T
    yy, xx = np.indices((h, w))
    light = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f")
    texture = abs(light - cv2.GaussianBlur(light, (0, 0), 1.65))
    smooth = cv2.GaussianBlur(image.astype("f"), (3, 3), 0.8)
    gx, gy = np.gradient(smooth, axis=(0, 1))
    edge = np.sqrt(np.mean(gx * gx + gy * gy, axis=2))
    kernel = np.ones((3, 3), "uint8")
    radius = np.sqrt(weights @ ((pts - weights @ pts) ** 2).sum(1))
    first = candidates[0] >= 0.5
    features = []
    for j, m in enumerate(candidates):
        inside = (m >= 0.5).astype("uint8")
        expanded = cv2.dilate(inside, kernel, iterations=2)
        eroded = cv2.erode(inside, kernel)
        ring = (expanded - inside).astype(bool)
        boundary = (inside - eroded).astype(bool)
        fg = inside.astype(bool)
        area = fg.mean()
        side = max(0.01, np.sqrt(area))
        cx, cy = ((xx[fg].mean() + 0.5) / w, (yy[fg].mean() + 0.5) / h)
        distance = np.linalg.norm(np.array([cx, cy]) - weights @ pts)
        border = np.mean(
            (xx[fg] == 0) | (xx[fg] == w - 1) | (yy[fg] == 0) | (yy[fg] == h - 1)
        )
        contrast = (
            np.linalg.norm(smooth[fg].mean(0) - smooth[ring].mean(0))
            if ring.any()
            else 0
        )
        strength = edge[boundary].mean() if boundary.any() else 0
        hit, core, early, late, dwell = mass @ m[y, x]
        near = weights @ expanded[y, x]
        neg = m[oy, ox].mean() if outside else area
        features.append(
            [
                area,
                side,
                min(3, side / (0.1 + radius * 3)),
                distance,
                np.exp(-25 * border),
                np.sqrt(fg.sum()) / max(1, boundary.sum()),
                np.log1p(strength / 9),
                np.log1p(contrast / 60),
                np.log1p(texture[fg].mean() / 7),
                np.hypot(cx - 0.5, cy - 0.5),
                hit,
                near,
                hit / (0.18 + side),
                core,
                early,
                late,
                dwell,
                neg,
                hit - neg,
                hit * np.log1p(strength / 9),
                (fg & first).sum() / max(1, (fg | first).sum()),
                area * radius,
                j % 2,
                weights @ eroded[y, x],
            ]
        )
    f = np.array(features, dtype=float)
    assert np.isfinite(f).all() and f.shape == (len(LABELS), len(COLUMNS))
    return candidates, f


@lru_cache(maxsize=1)
def model():
    obj = json.loads(Path("run/gestures/weights.json").read_text())
    return np.asarray(obj["weights"]) / 4096.0


def predict(image, event, *, all_methods=False):
    masks, f = evidence(image, event)
    values = f @ model()
    best = int(values.argmax())
    if not all_methods:
        return masks[best]
    from affinity.support import propose

    variants = [
        propose(image, event),
        masks[0],
        masks[values[:2].argmax()],
        masks.mean(0),
        masks[2],
        masks[values.argmin()],
        masks[best],
    ]
    return variants, values
