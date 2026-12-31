"""Link one RGB click across eight sparse observations and bind 64 scene IDs."""

from itertools import combinations

import cv2
import numpy as np

from . import crossing, match


def encode(track):
    """Two bytes per observation. Half-pixel rounding on a bounded lattice."""
    track = np.asarray(track, float)
    if track.shape != (8, 2) or not np.isfinite(track).all():
        raise ValueError("expected eight finite xy positions")
    return np.rint(2 * track).clip(0, 254).astype(np.uint8).tobytes().hex()


def decode(code):
    a = np.frombuffer(bytes.fromhex(code), np.uint8)
    if a.size != 16 or 255 in a:
        raise ValueError("invalid anchor trajectory")
    return a.reshape(8, 2) / 2


def bind(model, code):
    """Use one fixed set of eight points per observation for all times."""
    path = decode(code)
    xy, _ = crossing.project(model.cloud, model.o, model.r, model.src[0])
    tag = model.cloud[:, 5] >> 5
    selected = []
    for i, p in enumerate(path):
        ids = np.flatnonzero(tag == i)
        if len(ids) < 8:
            raise ValueError("missing source points")
        d = ((xy[ids] - p) ** 2).sum(1)
        selected.append(ids[np.argsort(d, kind="stable")[:8]])
    return np.concatenate(selected)


def sample(field, xy):
    return cv2.remap(
        field,
        xy.astype("f")[:, None, :],
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[:, 0].astype(float)


def routes(end):
    """Every chronologically ordered way of reaching one source from frame 3."""
    if end == 0:
        return [(1, 0)]
    return [
        (1, *middle, end)
        for k in range(end - 1)
        for middle in combinations(range(2, end), k)
    ]


def track(images, clicks):
    """Prefer routes with small forward-backward and RGB patch disagreement."""
    clicks = np.asarray(clicks, float)
    if (
        images.shape != (8, 128, 128, 3)
        or images.dtype != np.uint8
        or clicks.ndim != 2
        or clicks.shape[1] != 2
        or not len(clicks)
        or not np.isfinite(clicks).all()
        or np.any((clicks < 0) | (clicks > 127))
    ):
        raise ValueError("expected eight RGB sources and in-frame xy clicks")
    flows = {}
    smooth = [cv2.GaussianBlur(im, (5, 5), 1.25).astype("f") for im in images]
    paths = {
        k: np.repeat(clicks[:, None, :], 8, axis=1)
        for k in ("screen", "direct", "chain", "consensus")
    }
    traces = [[] for _ in clicks]
    start = sample(smooth[1], clicks)
    # Cache common prefixes so each edge field is computed once.
    states = {(1,): (clicks, np.zeros(len(clicks)))}
    for end in (0, 2, 3, 4, 5, 6, 7):
        choices = routes(end)
        positions, costs = [], []
        for route in choices:
            a, b = route[-2:]
            if (a, b) not in flows:
                flows[a, b] = -match.displacement(images[b], images[a])
                flows[b, a] = -match.displacement(images[a], images[b])
            at, previous = states[route[:-1]]
            raw = at + sample(flows[a, b], at)
            p = raw.clip(0, 127)
            reverse = p + sample(flows[b, a], p)
            cycle = np.linalg.norm(reverse - at, axis=1)
            edge = np.linalg.norm(p - raw, axis=1)
            cost = previous + np.log1p((cycle / 1.5) ** 2) + edge + 0.12 * (b - a) ** 2
            states[route] = p, cost
            color = np.abs(sample(smooth[b], p) - start).mean(1)
            costs.append(cost + np.log1p((color / 22) ** 2))
            positions.append(p)
        x = np.stack(positions, axis=1)
        c = np.stack(costs, axis=1)
        w = np.exp(-(c - c.min(1, keepdims=True)))
        w /= w.sum(1, keepdims=True)
        # Weighted medoid keeps the result on an actual route.
        dist = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=3)
        score = (np.minimum(dist, 8) * w[:, None, :]).sum(2)
        best = np.argmin(score, axis=1)
        paths["direct"][:, end] = x[:, 0]
        paths["chain"][:, end] = x[:, -1]
        paths["consensus"][:, end] = x[np.arange(len(x)), best]
        for i, j in enumerate(best):
            traces[i].append(
                {
                    "route": crossing.TIMES[list(choices[j])].tolist(),
                    "weight": round(float(w[i, j]), 4),
                    "spread": round(float(score[i, j]), 4),
                }
            )
    return paths, traces
