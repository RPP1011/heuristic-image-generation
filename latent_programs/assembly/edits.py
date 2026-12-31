"""Scoring-only click edits on aligned reference and predicted point clouds.

Reference segments determine test clicks and target masks. A group edit
itself requires only the clicked predicted point and the inferred partition.
"""

import numpy as np
from scipy.spatial import cKDTree


def _validate(points, labels, xyz, parts):
    points, xyz = np.asarray(points, dtype=float), np.asarray(xyz, dtype=float)
    labels, parts = np.asarray(labels), np.asarray(parts)
    for cloud, ids in ((points, labels), (xyz, parts)):
        if (
            cloud.ndim != 2
            or cloud.shape[1] != 3
            or not len(cloud)
            or not np.isfinite(cloud).all()
        ):
            raise ValueError("expected a nonempty finite N x 3 cloud")
        if ids.shape != (len(cloud),) or ids.dtype.kind not in "iu":
            raise ValueError("expected one integer ID per point")
    return points, labels, xyz, parts


def _nearest(points, xyz):
    """Map each reference sample to one prediction. First row breaks ties."""
    tree = cKDTree(xyz)
    distances, indices = tree.query(points, k=2)
    match = indices[:, 0].copy()
    # cKDTree tie order is unspecified. Include coincident predictions.
    tied = np.flatnonzero(distances[:, 0] == distances[:, 1])
    if len(tied):
        radii = np.nextafter(distances[tied, 0], np.inf)
        for i, options in zip(tied, tree.query_ball_point(points[tied], radii)):
            match[i] = min(options)
    return match


def _records(points, labels, xyz, parts):
    transfer = _nearest(points, xyz)
    records = []
    for label, count in zip(*np.unique(labels, return_counts=True)):
        if 20 * count < len(points):
            continue
        ids = np.flatnonzero(labels == label)
        segment = points[ids]
        distance = np.sum((segment - segment.mean(axis=0)) ** 2, axis=1)
        anchor = int(ids[distance.argmin()])
        snap = int(transfer[anchor])
        group = parts[snap]
        records.append(
            {
                "label": int(label),
                "anchor": anchor,
                "snap": snap,
                "group": int(group),
                "count": int(np.count_nonzero(parts == group)),
            }
        )
    return transfer, records


def clicks(points, labels, xyz, parts):
    """Return JSON records in ascending reference-label order.

    Each segment covering at least 5% of the reference points contributes
    one central sampled point. anchor indexes points, snap indexes xyz, group
    is the inferred ID to recolor and count is the predicted point budget.
    """
    return _records(*_validate(points, labels, xyz, parts))[1]


def _overlap(selected, target):
    hits = np.count_nonzero(selected & target)
    outside = np.count_nonzero(selected & ~target)
    size = np.count_nonzero(target)
    return hits / (size + outside), hits / size, outside / (hits + outside)


def _oracle(target, groups):
    """Exact unrestricted maximum IoU and minimum number of groups attaining it."""
    hits = np.bincount(groups, weights=target.astype(float))
    size = np.bincount(groups)
    # At optimal IoU r, adding a group helps iff hits > r * outside.
    # Equivalently, groups above a purity threshold must all be included.
    pure = np.flatnonzero(hits)
    order = pure[np.argsort(-hits[pure] / size[pure], kind="stable")]
    correct = hits[order].cumsum()
    overlap = correct / (target.sum() + size[order].cumsum() - correct)
    best = int(overlap.argmax())
    return float(overlap[best]), best + 1


def score(points, labels, xyz, parts):
    """Mean over eligible clicks on one identity. See EDITS.md for definitions."""
    points, labels, xyz, parts = _validate(points, labels, xyz, parts)
    transfer, records = _records(points, labels, xyz, parts)
    if not records:
        raise ValueError("no reference segment covers 5% of the points")
    # Compress arbitrary group IDs so a sparse numbering cannot inflate bincount.
    groups = np.unique(parts[transfer], return_inverse=True)[1].ravel()
    rows = []
    for record in records:
        target = labels == record["label"]
        group = parts == record["group"]
        center = xyz[record["snap"]]
        distance = np.sum((xyz - center) ** 2, axis=1)
        closest = np.argsort(distance, kind="stable")[: record["count"]]
        spatial = np.zeros(len(xyz), dtype=bool)
        spatial[closest] = True
        rows.append(
            (
                *_overlap(group[transfer], target),
                *_overlap(spatial[transfer], target),
                *_oracle(target, groups),
                np.linalg.norm(points[record["anchor"]] - center),
                group.mean(),
            )
        )
    keys = (
        "group_iou",
        "group_recall",
        "group_spill",
        "nearest_iou",
        "nearest_recall",
        "nearest_spill",
        "oracle_iou",
        "oracle_groups",
        "snap_distance",
        "edited_fraction",
    )
    return dict(zip(keys, np.mean(rows, axis=0).tolist()))
