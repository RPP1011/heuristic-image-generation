"""Condition every refinement on words using pooled, smoothed histograms.

Factor a split into its contrast band and the specific split within that
band. Learn a coarse spatial distribution for contrast, pooling evidence
for exact orientations and colors over the entire frame. No region labels,
boxes, token positions or word meanings enter the tables.
"""

import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

_LEVELS = (4, 8, 16)
_BANDS = 8
_SCALE = 64.0  # Signed byte log ratios, with a step of 1/64 nat.


def _words(text):
    # Each term contributes once per photo, even across repeated captions.
    return set(re.findall(r"[a-z]{2,}", text.lower()))


def _matrix(texts, vocabulary):
    lookup = {str(w): i for i, w in enumerate(vocabulary)}
    indices = []
    starts = [0]
    for text in texts:
        indices.extend(sorted(lookup[w] for w in _words(text) if w in lookup))
        starts.append(len(indices))
    return csr_matrix(
        (np.ones(len(indices), np.float32), indices, starts),
        shape=(len(texts), len(vocabulary)),
    )


def _hist(ids, bins):
    rows = np.arange(len(ids))[:, None]
    return (
        np.bincount((rows * bins + ids).ravel(), minlength=len(ids) * bins)
        .reshape(len(ids), bins)
        .astype(np.float32)
    )


def _encode(ratio):
    return np.rint(_SCALE * np.log(ratio)).clip(-127, 127).astype(np.int8)


def _fit_scale(grids, centers, docs):
    n = grids.shape[1]
    ids = grids.reshape(len(grids), -1).astype(np.int32)
    frequency = _hist(ids, 128)
    marginal = frequency.sum(axis=0, dtype=float) + 1
    # Weighted quantiles keep detail bands populated. Equal RMS values
    # share one band, including when most samples are low-contrast splits.
    energy = np.sqrt(np.mean(np.square(centers.astype(float)), axis=1))
    _, inv = np.unique(energy, return_inverse=True)
    mass = np.bincount(inv, weights=marginal)
    bands = np.floor(_BANDS * (np.cumsum(mass) - mass / 2) / mass.sum()).astype(int)[
        inv
    ]
    onehot = np.eye(_BANDS)[bands]
    prior = marginal @ onehot
    term = docs.T @ frequency
    grouped = term @ onehot
    # P(split | word, energy) shrunk to the within-band marginal.
    base = marginal / prior[bands]
    strength = 24 * (n / 4)
    within = (term + strength * base) / (grouped[:, bands] + strength)
    # P(energy | word) is a backoff for sparse word-position counts.
    global_base = np.maximum(prior, 1) / np.maximum(prior, 1).sum()
    global_ratio = (grouped / global_base + 4 * strength) / (
        grouped.sum(1, keepdims=True) + 4 * strength
    )
    y, x = np.indices((n, n))
    zones = ((y * 4 // n) * 4 + (x * 4 // n)).ravel()
    local = _hist(zones * _BANDS + bands[ids], 16 * _BANDS)
    totals = local.sum(axis=0, dtype=float).reshape(16, _BANDS) + 1
    local_base = totals / totals.sum(axis=-1, keepdims=True)
    spatial = (docs.T @ local).reshape(len(term), 16, _BANDS)
    backoff = global_ratio[:, None, :] * local_base
    backoff /= backoff.sum(axis=-1, keepdims=True)
    smooth = 32 * (n / 4)
    spatial = (spatial + smooth * backoff) / (
        spatial.sum(axis=-1, keepdims=True) + smooth
    )
    return {
        f"band{n}": bands.astype(np.uint8),
        f"split{n}": _encode(within / base),
        f"place{n}": _encode(spatial / local_base),
    }


def fit(train, centers, texts):
    """Fit on aligned image grids and joined captions. Return flat NPZ arrays."""
    texts = list(texts)
    counts = Counter(w for t in texts for w in _words(t) if len(w) <= 24)
    minimum = max(3, len(texts) // 1000)
    keep = [w for w, k in counts.items() if minimum <= k <= 0.65 * len(texts)]
    terms = sorted(keep, key=lambda w: (-counts[w], w))[:2048]
    # S24 avoids pickle and a four-byte Unicode character overhead.
    result = {
        "terms": np.asarray(terms, dtype="S24"),
        "support": np.array([counts[w] for w in terms], np.int32),
        "documents": np.array([len(texts)], np.int32),
    }
    docs = _matrix(texts, terms)
    for n in _LEVELS:
        if train[n].shape != (len(texts), n, n) or centers[n].shape != (128, 12):
            raise ValueError("inconsistent grid, split dictionary or caption count")
        result.update(_fit_scale(train[n], centers[n], docs))
    return result


def _coefficients(weights, texts):
    matrix = _matrix(texts, np.char.decode(weights["terms"], "ascii"))
    # Captions give correlated cues. Weight distinctive words more highly,
    # keeping total evidence bounded even for a long list of related terms.
    df = weights["support"]
    idf = np.log((weights["documents"][0] + 1) / (df + 1)).astype(np.float32)
    matrix.data *= np.sqrt(idf[matrix.indices])
    count = np.diff(matrix.indptr)
    norm = np.maximum(np.asarray(matrix.sum(1)).ravel(), 1e-8)
    strength = np.minimum(1.8, 1 + 0.35 * np.log(np.maximum(count, 1)))
    matrix.data *= np.repeat(strength / norm, count)
    return matrix


def plan(weights, texts):
    """Cache the combined text contribution at all three scales for this batch."""
    docs = _coefficients(weights, list(texts))
    out = {}
    for n in _LEVELS:
        within = docs @ weights[f"split{n}"]
        spatial = docs @ weights[f"place{n}"].reshape(
            len(weights["terms"]), 16 * _BANDS
        )
        out[n] = (within / _SCALE, spatial.reshape(len(within), 16, _BANDS) / _SCALE)
    return out


def _interpolate(spatial, n, y, x):
    # Bilinear interpolation between the centers of the 4×4 spatial bins.
    ys, xs = [
        np.clip((np.asarray(a, dtype=np.float32) + 0.5) * (4 / n) - 0.5, 0, 3)
        for a in (y, x)
    ]
    i, j = ys.astype(int), xs.astype(int)
    fy, fx = (ys - i)[:, None], (xs - j)[:, None]
    rows = np.arange(len(spatial))

    def read(yy):
        return (
            spatial[rows, yy * 4 + j] * (1 - fx)
            + spatial[rows, yy * 4 + np.minimum(j + 1, 3)] * fx
        )

    return (read(i) * (1 - fy) + read(np.minimum(i + 1, 3)) * fy).astype(np.float32)


def vote(weights, n, prepared, y, x):
    """Return B×128 additive log ratios over each position's marginal prior."""
    within, spatial = prepared[n]
    return within + _interpolate(spatial, n, y, x)[:, weights[f"band{n}"]]


def explain(weights, n, text, y, x, split):
    """Show which terms supported one choice, in natural log units."""
    doc = _coefficients(weights, [text])
    band = int(weights[f"band{n}"][split])
    terms = []
    for idx, weight in zip(doc.indices, doc.data, strict=True):
        local = _interpolate(weights[f"place{n}"][idx : idx + 1], n, [y], [x])[0, band]
        exact = weights[f"split{n}"][idx, split]
        terms.append(
            {
                "term": weights["terms"][idx].decode("ascii"),
                "support": int(weights["support"][idx]),
                "weight": float(weight),
                "energy": float(local / _SCALE),
                "within_band": float(exact / _SCALE),
                "contribution": float(weight * (local + exact) / _SCALE),
            }
        )
    return {
        "band": band,
        "log_ratio": sum(t["contribution"] for t in terms),
        "terms": terms,
    }
