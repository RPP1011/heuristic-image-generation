"""Transport a constellation of RGB landmarks, estimating a local frame per step."""

import cv2
import numpy as np

from .tracker import DATES, sample

RING = np.array(
    [(0, 0)]
    + [(x, y) for d in (3, 6) for y in (-d, 0, d) for x in (-d, 0, d) if x or y],
    dtype="f",
)


def lk(a, b, p, guess, h, scale):
    opts = {
        "winSize": (h, h),
        "maxLevel": scale,
        "minEigThreshold": 1e-6,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 14, 0.04),
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
    }
    q, ok, e = cv2.calcOpticalFlowPyrLK(a, b, p, guess.copy(), **opts)
    u, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p.copy(), **opts)
    error = np.linalg.norm(u - p, axis=-1)
    valid = ((ok & back).ravel() > 0) & (np.max(abs(q - 63.5), axis=1) <= 66)
    reliability = (
        valid
        / (1 + (error / 1.25) ** 2)
        / (1 + (np.where(valid, e.ravel(), 1000) / 25) ** 2)
    )
    return q, reliability


def motion(a, b, p, velocity, dt, h):
    # Scale hypotheses around the velocity prediction. Adapt between
    # following a fast fragment and re-locking onto a stopped one.
    guess = p + velocity * dt
    choices = [lk(a, b, p, guess, h, 1), lk(a, b, p, p, h + 4, 2)]
    q = np.stack([x for x, w in choices], 1)
    reliability = np.stack([w for x, w in choices], 1)
    distance = np.linalg.norm(q - guess[:, None], axis=2)
    score = (reliability + 0.002) / (1 + (distance / (3 * dt)) ** 2)
    i = np.arange(len(q))
    j = score.argmax(1)
    return q[i, j], reliability[i, j]


def follow(frames, pos, dates=DATES, h=7, radius=1):
    p = pos.astype("f")
    anchors = RING * radius
    n = len(anchors)
    local = p[:, None] + anchors
    rgb = sample(frames[3], local).astype("f")
    weights = (0.42 + 0.58 * np.exp(-abs(rgb - rgb[:, :1]).mean(2) / 30)) * np.exp(
        -(anchors**2).sum(1) / 66
    )
    weights[:, 0] = 2
    prev = 3
    velocity = np.zeros_like(local)
    for t in sorted(k for k in frames if k > 3):
        dt = t - prev
        q, w = motion(
            frames[prev],
            frames[t],
            local.reshape(-1, 2),
            velocity.reshape(-1, 2),
            dt,
            h,
        )
        w = w.reshape(-1, n) * weights
        v = (q.reshape(-1, n, 2) - local) / dt
        # Compact robust estimate of local translation with an inertial prior.
        v = np.where((abs(v - velocity) < 16).all(2)[:, :, None], v, velocity)
        residual = v - velocity
        sq = ((residual[:, :, None] - residual[:, None]) ** 2).sum(-1)
        votes = (1 / (1 + sq / 6) * w[:, None]).sum(2)
        idx = votes.argmax(1)
        middle = residual[np.arange(len(p)), idx][:, None]
        support = w / (1 + ((residual - middle) ** 2).sum(2) / 5)
        # Local rotation and expansion are estimated by weighted least squares.
        # A small penalty toward a translation protects very smooth patches.
        pts = local - p[:, None]
        a = np.concatenate([np.ones_like(pts[:, :, :1]), pts], 2)
        wt = a.transpose(0, 2, 1) * support[:, None]
        gram = wt @ a
        gram += np.diag([0.045, 16, 16])
        rhs = wt @ v
        rhs[:, 0] += 0.045 * velocity[:, 0]
        affine = np.linalg.solve(gram, rhs)
        step = a @ affine
        trust = w[:, :, None] / (
            w[:, :, None] + 0.25 + ((v - step) ** 2).sum(2, keepdims=True) / 4
        )
        move = step + trust * (v - step)
        velocity = 0.14 * velocity + 0.86 * move
        next_local = local + move * dt
        p = next_local[:, 0]
        norm = np.linalg.norm(next_local - p[:, None], axis=2, keepdims=True)
        local = p[:, None] + (next_local - p[:, None]) * np.minimum(
            1, 11 / (norm + 0.001)
        )
        if t in dates:
            yield t, p.copy()
        prev = t
