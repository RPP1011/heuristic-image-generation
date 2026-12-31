"""Separate broad color from oriented detail using one shared direction across scales."""

import cv2
import numpy as np

from contours.fit import MASS
from quality.fit import blur


def surface(views, signed, ids):
    assert views.dtype == np.float32
    valid = 0.12 + 0.88 * np.clip(0.5 + signed / 8, 0, 1)
    valid = np.stack([blur(t, 2.2) for t in valid])
    # Coarse appearance always combines all supports, including weak ones.
    prior = MASS[:, None, None] * valid
    prior /= prior.sum(0)
    coarse = np.stack([blur(x, 7.0) for x in views])
    mid = np.stack([blur(x, 1.55) for x in views])
    bands = [mid - coarse, views - mid]
    # Estimate local 3 x 3 Gram matrices across RGB observations. Each row
    # measures the signed derivative structure in both bands and both axes.
    gram = np.zeros((3, 3, *views.shape[1:3]), "f")
    for band in bands:
        y = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in band])
        d = np.stack(
            [
                [
                    cv2.Sobel(t, cv2.CV_32F, a, b, scale=0.125)
                    for a, b in [(0, 1), (1, 0)]
                ]
                for t in y
            ]
        )
        for i in range(3):
            for j in range(i + 1):
                g = blur((d[i] * d[j]).sum(0), 5.5)
                gram[i, j] += g
                if i != j:
                    gram[j, i] += g
    # Power iteration in the positive cone. A small pull to the prior
    # during each update regularizes weak evidence. Share a direction
    # across both bands to keep the fine and coarse edges in phase.
    prior_sqrt = np.sqrt(prior)
    gram *= prior_sqrt[:, None] * prior_sqrt[None]
    direction = prior_sqrt
    for _ in range(4):
        response = np.einsum("ijhw,jhw->ihw", gram, direction)
        response = np.maximum(0, response) + 1.85 * prior_sqrt
        direction = response / np.sqrt((response**2).sum(0))
    weights = direction * prior_sqrt
    weights /= weights.sum(0)
    # Average within each binding and feather. Give the same mixture to
    # all channels. Retain a lower bound for all three views.
    grid = ids.repeat(4, 0).repeat(4, 1)
    area = np.maximum(1, np.bincount(grid.ravel()))
    local = []
    for row in weights:
        mean = np.bincount(grid.ravel(), row.ravel()) / area
        smooth = 0.70 * row + 0.30 * mean[grid]
        local.append(blur(smooth.astype("f"), 2.1))
    detail = 0.82 * np.stack(local) + 0.18 * MASS[:, None, None]
    broad = 0.60 * prior + 0.40 * detail
    assert np.allclose(detail.sum(0), 1, atol=1e-5)
    light = np.einsum("ihw,ihwc->hwc", broad, coarse)
    texture = np.einsum("ihw,ihwc->hwc", detail, bands[0] + bands[1])
    out = light + 1.06 * texture
    shares = np.concatenate([a[:, grid > 0] for a in [broad, detail]], axis=1)
    return out.clip(0, 255).astype("f"), shares
