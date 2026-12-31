"""Pooled silhouette families with two editable modes of shape variation.

Each family stores a mean signed distance field and two standard-deviation
directions. Aspect and foreground coverage move with those same directions.
A cell of the stored field represents a fixed fraction of the object's box.
No source polygons, masks, image keys or per-instance coefficients are saved.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial.distance import cdist

_SIDE = 25
_SCALE = 8192
_ATTR = _SIDE * np.array([0.5, 0.9])


def _shape(row):
    x, y, w, h = row["bbox"]
    polygons = row["segmentation"]
    if w <= 0 or h <= 0 or not isinstance(polygons, list):
        return None
    # Area sample the polygon in its normalized box. Source RGB never enters.
    n = _SIDE * 4
    image = Image.new("L", (n, n))
    draw = ImageDraw.Draw(image)
    for points in polygons:
        if len(points) < 6 or len(points) % 2:
            continue
        xy = np.asarray(points, dtype=float).reshape(-1, 2)
        if not np.isfinite(xy).all():
            continue
        xy = (xy - [x, y]) * (n - 1) / [w, h]
        draw.polygon(np.rint(xy).astype(int).ravel().tolist(), fill=255)
    mask = np.asarray(image.resize((_SIDE, _SIDE), Image.Resampling.BOX)) >= 100
    if mask.sum() < 4:
        return None
    padded = np.pad(mask, 1)
    signed = ndimage.distance_transform_edt(padded) - ndimage.distance_transform_edt(
        ~padded
    )
    field = np.tanh(signed[1:-1, 1:-1] / 2)
    attrs = [np.clip(np.log(w / h), -3, 3), mask.mean()] * _ATTR
    return np.r_[field.ravel(), attrs]


def _families(x, weights):
    """Reflection-invariant Lloyd iterations with small families folded back."""
    flipped = x.copy()
    flipped[:, :-2] = (
        x[:, :-2].reshape(-1, _SIDE, _SIDE)[:, :, ::-1].reshape(len(x), -1)
    )
    # Seed from high-ranked shapes far from previous means. Use a quantile
    # below the maximum to avoid making a family for a single distant outlier.
    means = x[:1]
    limit = min(4, len(x) // 4)
    while len(means) < limit:
        error = np.minimum(cdist(x, means), cdist(flipped, means)).min(axis=1) * weights
        threshold = np.quantile(error, 0.88)
        if threshold < 0.5:
            break
        seed = np.flatnonzero(error >= threshold)[0]
        means = np.vstack([means, x[seed]])
    for _ in range(12):
        direct = cdist(x, means)
        reverse = cdist(flipped, means)
        group = np.minimum(direct, reverse).argmin(axis=1)
        counts = np.bincount(group, minlength=len(means))
        if counts.min() < 4:
            means = np.delete(means, counts.argmin(), axis=0)
            continue
        ids = np.arange(len(x)), group
        flips = reverse[ids] < direct[ids]
        aligned = np.where(flips[:, None], flipped, x)
        subsets = [
            (aligned[group == i], weights[group == i]) for i in range(len(means))
        ]
        result = subsets, group, flips
        new = np.stack([np.average(values, axis=0, weights=w) for values, w in subsets])
        if np.allclose(means, new):
            break
        means = new
    return result


def _pool(values, weights):
    w = weights / weights.sum()
    center = w @ values
    residual = (values - center) * np.sqrt(w[:, None])
    # PCA via the smaller instance Gram matrix. Modes already include their
    # standard deviations. Fix arbitrary eigenvector signs for reproducibility.
    _, u = np.linalg.eigh(residual @ residual.T)
    modes = u[:, -2:][:, ::-1].T @ residual
    for mode in modes:
        if mode[np.abs(mode).argmax()] < 0:
            mode *= -1
    coeff = np.vstack([center, modes])
    field = coeff[:, :-2].reshape(3, _SIDE, _SIDE)
    peak = np.max(np.abs(field), axis=(1, 2))
    quantized = np.rint(field / np.maximum(peak, 1e-8)[:, None, None] * 127).astype(
        np.int8
    )
    meta = np.column_stack([peak, coeff[:, -2:] / _ATTR])
    return quantized, np.rint(meta * _SCALE).astype(np.int16)


def fit(rows, return_labels=False):
    """Fit one category from quality-ranked COCO polygon annotations.

    At least four usable rows are required. With four families the stored
    payload is about 7.4 KiB even before compression. Earlier rows receive
    greater weight, without requiring any label or image information.
    With return_labels=True also return one family index and horizontal flip
    flag per input row, for aligning texture samples to the family. Skipped
    rows get index -1 and flag False. Assignments stay out of the weights.
    """
    parsed = [_shape(row) for row in rows]
    keep = np.array([value is not None for value in parsed], dtype=bool)
    valid = [value for value in parsed if value is not None]
    if len(valid) < 4:
        raise ValueError("expected at least four usable polygon annotations")
    families, labels, flips = _families(
        np.stack(valid), np.linspace(1, 0.45, len(valid))
    )
    fields, meta = zip(*[_pool(x, w) for x, w in families], strict=True)
    weights = {
        "fields": np.stack(fields),
        "meta": np.stack(meta),
        "counts": np.array([len(x) for x, _ in families], dtype=np.uint16),
    }
    if not return_labels:
        return weights
    assignments = np.full(len(parsed), -1, dtype=np.int32)
    reflected = np.zeros(len(parsed), dtype=bool)
    assignments[keep], reflected[keep] = labels, flips
    return weights, assignments, reflected


def _tight(mask):
    # Retain the main component. Avoid single-pixel islands and tiny pinholes
    # but leave substantial openings intact.
    pieces, count = ndimage.label(mask, np.ones((3, 3)))
    if not count:
        raise ValueError("empty silhouette")
    mask = pieces == (1 + np.bincount(pieces.ravel())[1:].argmax())
    holes = ndimage.binary_fill_holes(mask) & ~mask
    parts, _ = ndimage.label(holes)
    mask |= holes & (np.bincount(parts.ravel())[parts] < 8)
    box = Image.fromarray(mask).getbbox()
    return mask[box[1] : box[3], box[0] : box[2]]


def sample(weights, seed, controls=None):
    """Return a tight binary uint8 silhouette and the sampled control values."""
    rng = np.random.default_rng(seed)
    counts = weights["counts"]
    family = int(rng.choice(len(counts), p=counts / counts.sum()))
    z = np.r_[1.0, np.clip(rng.normal(0, 0.75, size=2), -1.6, 1.6)]
    flip = bool(rng.integers(2))
    if controls is not None:
        family = controls["family"]
        z = np.r_[1.0, controls["coefficients"]]
        flip = controls["flip"]
        if z.shape != (3,) or not np.isfinite(z).all() or not 0 <= family < len(counts):
            raise ValueError("invalid shape coordinates")
    meta = weights["meta"][family] / _SCALE
    logaspect, coverage = z @ meta[:, 1:]
    field = np.einsum("i,ijk->jk", z * meta[:, 0] / 127, weights["fields"][family])
    # Counteract erosion of thin structures by calibrating the zero contour
    # against the pooled foreground fraction. Bound contour displacement.
    score = ndimage.zoom(field, 128 / _SIDE, order=3)
    coverage = float(np.clip(coverage, 0.04, 1))
    cutoff = float(np.clip(np.quantile(score, 1 - coverage), -0.45, 0.45))
    if score.max() < cutoff:
        cutoff = float(np.quantile(score, 1 - coverage))
    mask = _tight(score >= cutoff)
    aspect = float(np.exp(np.clip(logaspect, -3, 3)))
    width, height = round(128 * min(1, aspect)), round(128 * min(1, 1 / aspect))
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    values = np.asarray(resized)
    out = _tight(values >= min(100, int(values.max())))
    if flip:
        out = out[:, ::-1]
    trace = {
        "seed": int(seed),
        "family": family,
        "support": int(counts[family]),
        "coefficients": z[1:].tolist(),
        "flip": flip,
        "aspect": aspect,
        "coverage": coverage,
        "threshold": cutoff,
        "size": [out.shape[1], out.shape[0]],
    }
    return out.astype(np.uint8), trace
