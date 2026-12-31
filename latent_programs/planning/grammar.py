"""Recursive split productions with shared contrast roles and explicit backoff.

The two child dictionaries need not agree in ID order. Parent IDs do agree
at 4 and 8. Match child roles across scales by RMS contrast, using six
frequency bands per dictionary. There are no reads of same-level targets.
"""

import numpy as np

_K, _ROWS, _BANDS = 128, 512, 6


def _hist(index, target, rows, cols):
    pair = index.astype(np.int64) * cols + target
    return (
        np.bincount(pair.ravel(), minlength=rows * cols)
        .reshape(rows, cols)
        .astype(np.uint32)
    )


def fit(train, centers):
    """Count only split IDs. Store exact histograms, widening busy rows only."""
    w = {}
    for n in (8, 16):
        child = train[n]
        parent = train[n // 2]
        if child.shape != (len(child), n, n) or parent.shape != (
            len(child),
            n // 2,
            n // 2,
        ):
            raise ValueError("expected one aligned grid per level and photo")
        y, x = np.indices((n, n))
        row = 4 * parent[:, y // 2, x // 2].astype(np.int16) + (
            2 * (y % 2) + x % 2
        ).astype(np.int16)
        h = _hist(row, child, _ROWS, _K)
        prefix = str(n) + "_"
        overflow = h.max(axis=1) > 65535
        w[prefix + "counts"] = h.astype(np.uint16)
        w[prefix + "wide"] = h[overflow]
        w[prefix + "index"] = np.where(overflow, overflow.cumsum() - 1, -1).astype(
            np.int16
        )
        freq = h.sum(axis=0) + 1
        w[prefix + "prior"] = (freq / freq.sum()).astype(np.float32)
        energy = np.mean(centers[n].astype(float) ** 2, axis=1)
        # Equal-energy atoms share a role even under arbitrary ID permutations.
        unique, ids = np.unique(energy, return_inverse=True)
        mass = np.bincount(
            ids.ravel(), weights=freq.astype(float), minlength=len(unique)
        )
        bands = ((_BANDS * (mass.cumsum() - mass / 2) / mass.sum()).astype(np.uint8))[
            ids.ravel()
        ]
        w[prefix + "band"] = bands
        w[prefix + "roles"] = h @ (bands[:, None] == np.arange(_BANDS)).astype(
            np.uint32
        )
        if n == 16:
            ancestor = w["8_band"][train[4][:, y // 4, x // 4]]
            w["ancestor"] = _hist(
                row + _ROWS * ancestor.astype(np.int16),
                bands[child],
                _ROWS * _BANDS,
                _BANDS,
            )
    return w


def _counts(w, prefix, rows):
    out = w[prefix + "counts"][rows].astype(np.float32)
    index = w[prefix + "index"][rows]
    wide = index >= 0
    out[wide] = w[prefix + "wide"][index[wide]]
    return out


def _prob(w, n, keys):
    """Back off to parent identity and the other scale's quadrant roles."""
    prefix = str(n) + "_"
    prior = w[prefix + "prior"]
    bands = w[prefix + "band"]
    row = keys % _ROWS
    exact = _counts(w, prefix, row)
    parent = _counts(w, prefix, 4 * (row[:, None] // 4) + np.arange(4)).sum(axis=1)
    base = (parent + 96 * prior) / (parent.sum(axis=1, keepdims=True) + 96)
    # Reuse the *other* scale's relative role preferences, never its IDs.
    other = str(24 - n) + "_"
    other_roles = w[other + "roles"][row].astype(np.float32)
    their_prior = np.bincount(
        w[other + "band"], weights=w[other + "prior"], minlength=_BANDS
    )
    ratio = (other_roles + 96 * their_prior) / np.maximum(their_prior, 1e-12)
    transfer = prior * ratio[:, bands]
    transfer /= transfer.sum(axis=1, keepdims=True)
    p = exact + 48 * base + 32 * transfer
    p /= p.sum(axis=1, keepdims=True)
    if n == 16:
        live = keys >= _ROWS
        if live.any():
            # Only predict six contrast classes with a grandparent. Keep
            # the more reliable local distribution within each class.
            h = w["ancestor"][keys[live] - _ROWS]
            mass = p[live] @ (bands[:, None] == np.arange(_BANDS))
            p[live] *= 128 + (h / np.maximum(mass, 1e-12))[:, bands]
            p[live] /= p[live].sum(axis=1, keepdims=True)
    return p


def vote(weights, n, known, y, x):
    """Natural log correction against scale marginal. Missing parent abstains."""
    y, x = np.asarray(y, dtype=int), np.asarray(x, dtype=int)
    batch = np.arange(len(y))
    parent = known[n // 2][batch, y // 2, x // 2].astype(int)
    keys = 4 * parent + 2 * (y % 2) + x % 2
    if n == 16 and 4 in known:
        grand = known[4][batch, y // 4, x // 4]
        band = weights["8_band"][grand.clip(min=0)].astype(int)
        keys += np.where(grand >= 0, (band + 1) * _ROWS, 0)
    keys[parent < 0] = -1
    correction = np.zeros((len(keys), _K), np.float32)
    live = keys >= 0
    if live.any():
        uniq, inverse = np.unique(keys[live], return_inverse=True)
        logs = np.log(_prob(weights, n, uniq) / weights[str(n) + "_prior"])
        correction[live] = logs[inverse.ravel()]
    return correction, keys


def explain(weights, n, key, split):
    """Report counts, context and smoothed probability for a proposed split."""
    key, split = int(key), int(split)
    if key < 0:
        return {"rule": "unknown parent", "support": 0}
    row = key % _ROWS
    counts = _counts(weights, str(n) + "_", np.array([row]))[0]
    result = {
        "parent": row // 4,
        "quadrant": ["NW", "NE", "SW", "SE"][row % 4],
        "split": split,
        "support": int(counts.sum()),
        "count": int(counts[split]),
        "p": float(_prob(weights, n, np.array([key]))[0, split]),
        "prior": float(weights[str(n) + "_prior"][split]),
        "transfer_support": int(weights[str(24 - n) + "_roles"][row].sum()),
    }
    if key >= _ROWS:
        h = weights["ancestor"][key - _ROWS]
        result.update(
            grandparent_band=key // _ROWS - 1,
            band_support=int(h.sum()),
            band_count=int(h[weights["16_band"][split]]),
        )
    return result
