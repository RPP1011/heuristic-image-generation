"""RGB-only surface motion with a robust camera estimate and persistent bindings."""

import cv2
import numpy as np

from assemblies.motion import flow, patch, sample
from assemblies.relations import dictionary

GRID = (
    np.stack(np.meshgrid(np.arange(5, 125, 5), np.arange(5, 125, 5)), -1)
    .reshape(-1, 2)
    .astype("f")
)
OFF = np.stack(np.meshgrid(np.arange(-5, 6), np.arange(-5, 6)), -1).reshape(-1, 2)
DATES = (11, 17, 23)


def design(p):
    x, y = ((p - 63.5) / 64).T
    return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], axis=1)


def project(gray, other):
    # Dominant smooth image flow under camera motion. Iteratively downweight
    # tracks which move independently, occlude or lose their correspondence.
    opts = {"winSize": (9, 9), "maxLevel": 2, "minEigThreshold": 1e-5}
    q, ok, _ = cv2.calcOpticalFlowPyrLK(gray, other, GRID, None, **opts)
    r, good, _ = cv2.calcOpticalFlowPyrLK(other, gray, q, None, **opts)
    residual = np.sum((GRID - r) ** 2, axis=1)
    use = (ok & good).ravel() / (1 + residual)
    xx = design(GRID)
    step = q - GRID
    penalty = np.diag([0.05, 0.25, 0.25, 2.0, 2.0, 2.0])
    w = use.copy()
    for scale in [3, 1, 0.5, 0.25, 0.15]:
        a = xx.T * w[None]
        beta = np.linalg.solve(a @ xx + penalty, a @ step)
        error = np.linalg.norm(step - xx @ beta, axis=1)
        w = use / (1 + (error / scale) ** 2)
    return beta


def bindings(rgb, xy):
    mono = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    v = patch(mono, xy)
    p = v - v.mean(1, keepdims=True)
    scores = p @ dictionary().T / 16
    return scores.argmax(1), scores.max(1)


def candidates(a, b, pos, prior, chain):
    # Preserve the address through a gap. Test local reappearance under
    # both a camera prior and independent motion against the source appearance.
    n = len(pos)
    pts = np.concatenate((prior[:, None] + OFF, chain[:, None] + OFF[::3]), 1)
    delta = np.array([(x, y) for y in range(-4, 5, 2) for x in range(-4, 5, 2)])

    # remap points in bounded chunks
    def read(im, xy):
        blur = cv2.GaussianBlur(im.astype("f"), (3, 3), 0.85)
        v = (xy[..., None, :] + delta).reshape(-1, 2)
        return np.concatenate(
            [sample(blur, t) for t in np.array_split(v, 1 + len(v) // 30000)]
        ).reshape(*xy.shape[:-1], 25, 3)

    ref = read(a, pos)
    cand = read(b, pts)
    dist = np.abs(cand - ref[:, None]).mean(3)
    wt = np.exp(-np.sum(delta**2, axis=1) / 14)
    appearance = np.log1p(dist / 11) @ wt / wt.sum()
    typ, strength = bindings(a, pos)
    gray = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    profiles = np.concatenate(
        [patch(gray, t) for t in np.array_split(pts.reshape(-1, 2), 10)]
    ).reshape(n, -1, 16)
    profiles -= profiles.mean(2, keepdims=True)
    sim = np.einsum("nkm,nm->nk", profiles, dictionary()[typ]) / 16
    loss = 1 - np.clip(sim / (profiles.std(2) + 1), -1, 1)
    prior_d = np.sum((pts - prior[:, None]) ** 2, 2)
    cost = (
        appearance
        + 0.28 * loss * np.minimum(1, strength[:, None] / 20)
        + 0.12 * np.log1p(prior_d / 9)
    )
    return pts[np.arange(n), cost.argmin(1)]


def trace(frames, pos, dates=DATES):
    origin = frames[3]
    mono = cv2.cvtColor(origin, cv2.COLOR_RGB2GRAY)
    camera = pos.copy()
    independent = pos.copy()
    for t in sorted(k for k in frames if k > 3):
        gray = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
        beta = project(mono, gray)
        camera = camera + design(camera.clip(-10, 137)) @ beta
        independent = independent + sample(flow(mono, gray), independent)
        if t in dates:
            match = candidates(origin, frames[t], pos, camera, independent)
            yield (
                t,
                {"fixed": pos, "camera": camera, "chain": independent, "bound": match},
            )
        mono = gray
