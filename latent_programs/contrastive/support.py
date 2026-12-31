"""Refine an initial noisy estimate against a second gesture, RGB and word evidence."""

import cv2
import numpy as np

from contours.support import path_shape, trace
from recurrence.features import DIM, features
from recurrence.response import upscale, weights
from referents.memory import index, prior
from referents.support import color_map
from seams.cut import evidence, links, segment


def frame(image):
    return image, index(image), features(image), links(image)


def visual(stats, indices, x, shape):
    """One contrast for each of full, placebo and conditioned reference pools."""
    precision, common = weights()
    colors = []
    for full in stats:
        _, odds = prior(full[:-DIM])
        colors.append(color_map(indices, odds))
    mass = stats[:, 1:2]
    direction = (stats[:, -DIM:] + 12 * common) / (mass + 12) - common
    structural = upscale(x @ (direction @ precision).T.astype("f"), shape).transpose(
        2, 0, 1
    )
    return np.float32(0.75 * np.stack(colors) + 0.95 * structural.clip(-2, 2))


def field(event, shape):
    return path_shape(*trace(event, "fit"), shape)[2:]


def estimate(data, seed, event, other, a, b, *, train=False, spatial=False):
    image, indices, x, edges = data
    shape = seed.shape
    r, g = field(event, shape)
    if other is not None:
        distance, hint = field(other, shape)
        rival = 0.0 if spatial else visual(b, indices, x, shape)
        contest = hint * np.clip((r - distance + 0.12) * 1.15, 0, 1)
    else:
        rival = contest = 0.0
    diff = 0.0 if spatial else visual(a, indices, x, shape) - rival
    # The two terms speak about the same photograph. Only the relative
    # evidence matters. Keep the scale fixed across placebo and real removals.
    logits = np.clip(diff, -2.2, 2.2)
    prior = cv2.GaussianBlur(seed, (0, 0), 1.75)
    area = 0.81 * (2 * prior - 1) + 0.44 * np.clip(1 - r, -2.7, 1)
    area += 0.30 * evidence(image, seed, r) - 1.55 * contest
    area[[0, -1], :] -= 1.6
    area[:, [0, -1]] -= 1.6
    core = (r < 0.17) & (seed >= 0.5)
    anchor = np.unravel_index((prior + 0.6 * g - 0.17 * r).argmax(), shape)
    core[anchor] = True

    def cut(score):
        cost = area + 0.84 * score
        cost[(r > 3.2) & (seed < 0.35)] = -50
        cost[core] = 50
        mask = segment(cost, edges).astype("uint8")
        n, labels, sizes, _ = cv2.connectedComponentsWithStats(mask)
        overlap = np.bincount(labels.ravel(), weights=(seed > 0.5).ravel(), minlength=n)
        keep = overlap >= np.maximum(4, sizes[:, 4] * 0.24)
        keep[labels[core]] = True
        keep[0] = False
        result = keep[labels]
        assert result.any() and not result.all()
        return result

    if spatial:
        return cut(0.0)
    if train:
        return np.stack([cut(logits[0]), cut(logits[2])])

    def grid(x):
        return cv2.resize(x.astype("f"), (32, 32), interpolation=cv2.INTER_AREA)

    masks = [grid(cut(v)) >= 0.5 for v in [0.0, *logits]]
    heat = np.stack([grid(d) for d in diff])
    return masks, np.rint(4096 * heat).clip(-32768, 32767).astype("int16")
