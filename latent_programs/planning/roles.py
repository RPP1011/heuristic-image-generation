"""Directional split attachments learned from anonymous image-code counts.

Only completed wavefronts at this scale are parents. Coarsening a split code
allows pairs of parents to share evidence without a cubic table of raw IDs.
"""

import numpy as np

_CODES = 128
_ROLES = 11
_OFFSETS = ((1, 0), (0, 1), (2, 0), (0, 2))
_RULES = ("north", "west", "north+west", "north+far_north", "west+far_west")
_RADIX = (_CODES + 1, _CODES + 1, _ROLES + 1, _ROLES + 1)


def _types(centers, counts):
    """Weighted clustering of amplitude-compressed split prototypes."""
    c = np.asarray(centers, float)
    if c.shape != (_CODES, 12) or not np.isfinite(c).all():
        raise ValueError("expected 128 finite 12-dimensional split prototypes")
    size = np.linalg.norm(c, axis=1)
    scale = np.median(size[size > 0]) if size.any() else 1
    points = c / (size[:, None] + scale)
    weight = np.sqrt(counts.astype(float) + 1)
    # Start at the commonest split and add distant, well-supported prototypes.
    means = [points[weight.argmax()]]
    dist = np.full(_CODES, np.inf)
    for _ in range(1, _ROLES):
        dist = np.minimum(dist, ((points - means[-1]) ** 2).sum(1))
        means.append(points[(dist * weight).argmax()])
    means = np.array(means)
    previous = None
    for _ in range(20):
        ids = ((points[:, None] - means) ** 2).sum(2).argmin(1)
        if np.array_equal(ids, previous):
            break
        previous = ids
        for r in range(_ROLES):
            subset = ids == r
            if subset.any():
                means[r] = np.average(points[subset], weights=weight[subset], axis=0)
    return ids.astype(np.uint8)


def _counts(source, target, rows):
    encoded = source.astype(np.int32) * _CODES + target
    return (
        np.bincount(encoded.ravel(), minlength=rows * _CODES)
        .reshape(rows, _CODES)
        .astype(np.uint32)
    )


def fit(train, centers):
    """Return flat arrays suitable for np.savez. No labels or other scales."""
    weights = {}
    for n in (8, 16):
        a = np.asarray(train[n])
        if (
            a.ndim != 3
            or a.shape[1:] != (n, n)
            or a.dtype.kind not in "iu"
            or not a.size
            or a.min() < 0
            or a.max() >= _CODES
        ):
            raise ValueError("expected nonempty N x n x n split codes in 0..127")
        total = np.bincount(a.ravel(), minlength=_CODES).astype(np.uint32)
        roles = _types(centers[n], total)
        t = roles[a]

        def pair(u, v, target):
            return _counts(_ROLES * u + v, target, _ROLES**2)

        weights[f"roles_{n}"] = roles
        weights[f"total_{n}"] = total
        weights[f"near_{n}"] = np.stack(
            [
                _counts(a[:, :-1, :], a[:, 1:, :], _CODES),
                _counts(a[:, :, :-1], a[:, :, 1:], _CODES),
            ]
        )
        weights[f"pairs_{n}"] = np.stack(
            [
                pair(t[:, :-1, 1:], t[:, 1:, :-1], a[:, 1:, 1:]),
                pair(t[:, 1:-1, :], t[:, :-2, :], a[:, 2:, :]),
                pair(t[:, :, 1:-1], t[:, :, :-2], a[:, :, 2:]),
            ]
        ).reshape(3, _ROLES, _ROLES, _CODES)
    return weights


def _posterior(counts, prior):
    return (counts + 128 * prior) / (counts.sum(axis=-1, keepdims=True) + 128)


def _evidence(weights, n, codes):
    """Each extra rule explains only the residual over its coarser parents."""
    total = weights[f"total_{n}"].astype(float) + 1
    prior = total / total.sum()
    near = weights[f"near_{n}"]
    pairs = weights[f"pairs_{n}"]
    north, west, far_n, far_w = codes
    table = weights[f"roles_{n}"]

    def role(i):
        return np.where(i < 0, -1, table[i].astype(int))

    u, v = role(north), role(west)
    counts, terms = [], []
    for hist, i in zip(near, (north, west), strict=True):
        c = np.where((i >= 0)[:, None], hist[i], 0)
        counts.append(c)
        terms.append(np.log(_posterior(c, prior) / prior))
    # Nearest neighbours often carry redundant evidence.
    attenuation = np.where((north >= 0) & (west >= 0), 0.75, 1.0)[:, None]
    terms = [term * attenuation for term in terms]
    for j, (a, b) in enumerate(((u, v), (u, far_n), (v, far_w))):
        hist = pairs[j]
        c = np.where(((a >= 0) & (b >= 0))[:, None], hist[a, b], 0)
        base = _posterior(hist.sum(axis=1)[a], prior)
        if j == 0:
            # Subtract what the two coarse roles already predict separately.
            side = _posterior(hist.sum(axis=0)[b], prior)
            base = prior * ((base / prior) * (side / prior)) ** 0.75
            base = base / base.sum(axis=1, keepdims=True)
        counts.append(c)
        terms.append(0.75 * np.log(_posterior(c, base) / base))
    combined = sum(terms)
    ratio = combined - np.log((prior * np.exp(combined)).sum(axis=1, keepdims=True))
    return ratio, prior, counts, terms


def vote(weights, n, known, y, x):
    """Predict one split per image. Trace keys encode the four visible inputs."""
    a = known[n]
    y, x = np.asarray(y, dtype=int), np.asarray(x, dtype=int)
    if (
        y.shape != (len(a),)
        or x.shape != y.shape
        or ((y < 0) | (x < 0) | (y >= n) | (x >= n)).any()
    ):
        raise ValueError("expected one in-bounds target coordinate per image")
    codes = []
    for dy, dx in _OFFSETS:
        rows = np.flatnonzero((y >= dy) & (x >= dx))
        value = np.full(len(a), -1, dtype=np.int32)
        value[rows] = a[rows, y[rows] - dy, x[rows] - dx]
        if dy + dx == 2:
            seen = value >= 0
            value[seen] = weights[f"roles_{n}"][value[seen]]
        codes.append(value)
    ratio, _, counts, _ = _evidence(weights, n, codes)
    keys = np.zeros(len(a), dtype=np.int32)
    for col, radix in zip(codes, _RADIX, strict=True):
        keys = keys * radix + col + 1
    absent = ~np.logical_or.reduce([c.any(1) for c in counts])
    ratio[absent] = 0
    keys[absent] = -1
    return ratio.astype(np.float32), keys


def explain(weights, n, key, split):
    """Give support for the strongest rule and the normalized combined odds."""
    key, split = int(key), int(split)
    if key == -1:
        return {
            "rule": "no supported parents",
            "support": 0,
            "split": split,
            "log_ratio": 0.0,
        }
    codes = []
    for radix in reversed(_RADIX):
        key, digit = divmod(key, radix)
        codes.insert(0, np.array([digit - 1]))
    ratio, prior, counts, terms = _evidence(weights, n, codes)
    j = max(
        range(len(terms)),
        key=lambda i: abs(terms[i][0, split]) if counts[i].any() else -1,
    )
    a, b, c, d = (int(v[0]) for v in codes)
    roles = weights[f"roles_{n}"]
    context = [
        (a,),
        (b,),
        (int(roles[a]), int(roles[b])),
        (int(roles[a]), c),
        (int(roles[b]), d),
    ]
    return {
        "rule": _RULES[j],
        "inputs": list(context[j]),
        "unit": "id" if j < 2 else "role",
        "support": int(counts[j].sum()),
        "hits": int(counts[j][0, split]),
        "split": split,
        "prior": float(prior[split]),
        "rule_log_contribution": float(terms[j][0, split]),
        "log_ratio": float(ratio[0, split]),
    }
