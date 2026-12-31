"""Estimate surface depth from the common parallax of nearby RGB tracks."""

import cv2
import numpy as np

from . import anchor


def trajectories(gray, points, window):
    """Follow all probes together. Discard each trajectory after its first bad step."""
    if (
        gray.ndim != 3
        or gray.dtype != np.uint8
        or gray.shape[1] != gray.shape[2]
        or len(gray) < 2
    ):
        raise ValueError("expected a sequence of square grayscale byte frames")
    scale = gray.shape[1] / 128
    positions = ((points + 0.5) * scale - 0.5).astype("f").reshape(-1, 1, 2)
    history = [points]
    valid = np.ones(len(points), bool)
    opts = {"winSize": (window, window), "maxLevel": 3, "minEigThreshold": 1e-4}
    for t in range(1, len(gray)):
        end, s, e = cv2.calcOpticalFlowPyrLK(
            gray[t - 1], gray[t], positions, None, **opts
        )
        back, ss, _ = cv2.calcOpticalFlowPyrLK(gray[t], gray[t - 1], end, None, **opts)
        valid &= (s.ravel() > 0) & (ss.ravel() > 0) & (e.ravel() < 22)
        valid &= np.linalg.norm(back - positions, axis=-1).ravel() < 0.8
        positions = end
        xy = (end.reshape(-1, 2) + 0.5) / scale - 0.5
        valid &= (xy >= 0).all(1) & (xy <= 127).all(1)
        history.append(np.where(valid[:, None], xy, np.nan))
        if not valid.any():
            break
    return np.stack(history)


def solve(history, cams, origin, radius):
    """Fit one distance per point to the full sequence of calibrated image rays."""
    first = cams[0]
    axes = first.rays(history[0])
    nominal = (origin - first.center) @ first.rotation[:, 2]
    xy = history[1:]
    valid = np.isfinite(xy).all(-1)
    left, right = [], []
    for j, pixels in enumerate(xy, 1):
        cam = cams[j]
        ray = (cam.rays(np.nan_to_num(pixels)) @ cam.rotation)[:, :2]
        a = axes @ cam.rotation
        b = (first.center - cam.center) @ cam.rotation
        left.append((a[:, :2] - ray * a[:, 2:]) * cam.focal)
        right.append((ray * b[2] - b[:2]) * cam.focal / radius)
    left = np.asarray(left) * valid[..., None]
    right = np.asarray(right) * valid[..., None]
    lsq = np.cumsum((left * left).sum(2), axis=0)
    z = np.cumsum((left * right).sum(2), axis=0) / np.maximum(lsq, 1e-9)
    energy = np.cumsum((right * right).sum(2), axis=0) - lsq * z**2
    n = np.arange(1, len(z) + 1)[:, None]
    rms = np.sqrt(np.maximum(0, energy / n))
    parallax = np.sqrt(lsq / n)
    usable = (
        valid
        & (n >= 3)
        & (z > 0.05)
        & (np.abs(z - nominal / radius) < 0.48)
        & (rms < 1.25)
        & (parallax > 6)
    )
    quality = parallax / (0.4 + rms) * np.minimum(1, n / 6)
    quality = np.where(usable, quality, 0)
    k = quality.argmax(0), np.arange(len(axes))
    return z[k], quality[k], rms[k], parallax[k], k[0] + 1


def gather(gray, cams, origin, radius, clicks, *, window=17, step=1):
    offset = np.indices((7, 7)).reshape(2, -1).T - 3
    offset = offset[np.linalg.norm(offset, axis=1) <= 3] * step
    candidates = clicks[:, None] + offset
    candidates = candidates.clip(0, 127)
    tracks = trajectories(gray, candidates.reshape(-1, 2), window)
    obs = solve(tracks, cams, origin, radius)
    return [x.reshape(len(clicks), -1) for x in obs] + [
        np.linalg.norm(candidates - clicks[:, None], axis=2)
    ]


def estimate(values, i, cam, click, o, r, baseline, q=0.3, width=4, minimum=10):
    depth, quality, rms, parallax, stop, distance = (x[i] for x in values)
    weight = np.exp(-0.5 * (distance / width) ** 2) * np.minimum(1, quality / 30)
    weight[quality < minimum] = 0
    if weight.sum() < 1:
        return baseline, {"fallback": True, "support": int(np.sum(weight > 0))}
    order = depth.argsort()
    k = order[np.searchsorted(weight[order].cumsum(), q * weight.sum())]
    point = cam.center + cam.rays(click) * depth[k] * r
    return anchor.center(point, o, r), {
        "fallback": False,
        "vote_index": int(k),
        "relative_depth": float(depth[k]),
        "end": int(stop[k]),
        "support": int(np.sum(weight > 0)),
        "parallax": float(parallax[k]),
        "rms": float(rms[k]),
    }


def estimates(gray, cams, origin, radius, clicks, baselines, *, window=17):
    if len(gray) != len(cams) or len(clicks) != len(baselines):
        raise ValueError("inconsistent frames or queries")
    if not len(clicks):
        return []
    clicks = np.asarray(clicks, float)
    if (
        clicks.shape != (len(baselines), 2)
        or not ((clicks >= 0) & (clicks <= 127)).all()
    ):
        raise ValueError("invalid click")
    values = gather(gray, cams, origin, radius, clicks, window=window)
    central = [a[:, [a.shape[1] // 2]] for a in values]
    result = []
    for i, click in enumerate(clicks):

        def fit(values, i=i, click=click, **kwargs):
            return estimate(
                values, i, cams[0], click, origin, radius, baselines[i], **kwargs
            )

        # A single track does not need to meet a pooled evidence threshold.
        single = list(central)
        single[1] = np.where(single[1] >= 10, 30, 0)
        result.append(
            {"pooled": fit(values), "median": fit(values, q=0.5), "single": fit(single)}
        )
    return result
