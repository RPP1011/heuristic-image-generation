"""Fit the two per-label probes from earlier automatic scene proposals.

Samples contain a grayscale search frame, the corresponding old automatic
latent and the parallel measurement record. No photo key, filename, category
annotation, reviewer correction or evaluation result enters the feature set.
"""

from collections import defaultdict

import numpy as np

from . import bridge_regions, edge_layout, region_primitives, region_profiles
from .learn_branches import learn


def extents(z, measurements):
    """Union descendants in the original measurement frame, before rounding."""
    parts = z["structure"].get("pieces", [])
    records = measurements["pieces"]
    if len(parts) != len(records):
        raise ValueError("One measurement is required for each piece")
    boxes = []
    for item in records:
        poly = np.asarray(item["polygon"])
        boxes.append(np.r_[poly.min(0), poly.max(0)])
    for j in reversed(range(len(parts))):
        k = parts[j].get("parent")
        if k is None:
            continue
        if not 0 <= k < j:
            raise ValueError("Parent must precede the child")
        p, q = boxes[k], boxes[j]
        boxes[k] = np.r_[np.minimum(p[:2], q[:2]), np.maximum(p[2:], q[2:])]
    return [(p["role"], q) for p, q in zip(parts, boxes) if p.get("role")]


def nearest(rects, box):
    """Use at most two automatic matches for an occurrence."""
    lo = np.maximum(rects[:, :2], box[:2])
    hi = np.minimum(rects[:, 2:], box[2:])
    common = np.maximum(0, hi - lo).prod(1)
    area = (rects[:, 2:] - rects[:, :2]).prod(1)
    overlap = common / np.maximum(1, area + (box[2:] - box[:2]).prod() - common)
    indices = np.argsort(-overlap, kind="stable")[:2]
    return indices[overlap[indices] >= 0.5]


def measure(gray):
    base = region_primitives.boxes(gray)
    rects = np.vstack([base, bridge_regions.search(gray, len(base))])
    fields = region_primitives.measurements(gray, rects)
    fields.update(region_profiles.profiles(gray, rects))
    width = len(fields)
    fields.update(edge_layout.layout(gray, rects))
    return rects, list(fields), width, np.stack(list(fields.values()), axis=1)


def fit(samples, roles):
    """Return JSON-serializable banks. Supply one frame per distinct photograph."""
    roles = sorted(set(roles))
    observations = []
    offsets = []
    pos = defaultdict(set)
    names = None
    for i, (gray, z, record) in enumerate(samples):
        if tuple(record["size"]) != gray.shape[::-1]:
            raise ValueError("Search and measurement coordinates must agree")
        q, fields, width, x = measure(gray)
        if names is not None and fields != names:
            raise ValueError("Inconsistent measurements")
        names = fields
        for label, box in extents(z, record):
            if label in roles:
                pos[label].update(len(offsets) + nearest(q, box))
        offsets.extend([i] * len(q))
        observations.append(x)
    if names is None:
        raise ValueError("Need automatic training scenes")
    x = np.vstack(observations)
    observations.clear()
    groups = np.asarray(offsets)
    banks = {}
    for key, size in [("pooled", width), ("layout", len(names))]:
        rules = {}
        counts = {}
        for role in roles:
            indices = sorted(pos[role])
            if not indices or len(np.unique(groups[indices])) < 3:
                continue
            trees = learn(x[:, :size], indices, groups)
            if trees:
                rules[role] = trees
                counts[role] = len(indices)
        banks[key] = {"fields": names[:size], "roles": rules, "counts": counts}
    return banks
