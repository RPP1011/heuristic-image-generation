"""Use motion observed before and after the starting frame to initialize velocity."""

import cv2
import numpy as np

from .consensus import camera
from .tracker import design, sample


def launch(frames, pos):
    # Search the same screen velocity in both temporal directions. Compare
    # multiple observations to avoid treating a single occluder as a moving part.
    h = 3
    g = 33
    radius = 12
    offsets = np.arange(-2 * radius, 2 * radius + 1, dtype="f") / 2
    xy = np.stack(np.meshgrid(offsets, offsets), axis=2).reshape(-1, 2)
    x, y = pos.astype(int).T

    def read(t, r):
        return cv2.copyMakeBorder(
            cv2.GaussianBlur(frames[t], (3, 3), 0.6), r, r, r, r, cv2.BORDER_REPLICATE
        )

    img = read(3, h)
    templates = [
        img[j : j + 2 * h + 1, i : i + 2 * h + 1] for i, j in zip(x, y, strict=True)
    ]
    costs = []
    beta = []
    for t in (1, 2, 4, 5):
        window = read(t, g)
        k = 2 * g + 1
        score = []
        for u, v, ref in zip(x, y, templates, strict=True):
            sq = (
                cv2.matchTemplate(window[v : v + k, u : u + k], ref, cv2.TM_SQDIFF)
                / ref.size
            )
            # Use local uncertainty to handle small deviations from linearity.
            dist = cv2.GaussianBlur(np.log1p(sq / 50), (5, 5), 0.75)
            score.append(sample(dist, xy * (t - 3) + g - h))
        costs.append(np.stack(score))
        beta.append(design(pos) @ camera(frames[3], frames[t]) / (t - 3))
    base = np.median(beta, axis=0)
    residual = np.linalg.norm(xy[None] - base[:, None], axis=2)
    cost = np.sort(costs, axis=0)
    robust = 0.12 * cost[0] + 0.39 * cost[1] + 0.42 * cost[2] + 0.07 * cost[3]
    energy = robust + 0.13 * np.log1p(residual**2 / 7)
    best = energy.argmin(1)
    k = np.arange(len(pos))
    speed = xy[best]
    departure = residual[k, best]
    gain = np.min(energy + np.maximum(0, residual - 1.4), axis=1) - energy[k, best]
    return speed, base, departure, gain, energy[k, best]
