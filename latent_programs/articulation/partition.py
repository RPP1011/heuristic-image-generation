"""Foreground-only geodesic assignment of a COCO person to rigid 2D links.

Pixel ownership is an inference from a silhouette and projected landmarks.
At a crossing, a visibly annotated link is preferred to an occluded one.
True depth order is unavailable and fully hidden limbs cannot be recovered.
"""

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# Link endpoints are the labels. Their parents are two indices earlier.
LINKS = (7, 8, 9, 10, 13, 14, 15, 16)


def _graph(mask, ids):
    """Undirected 8-neighborhood without shortcuts across missing corners."""
    left, right, weight = [], [], []
    for a, b, d in [
        (ids[1:], ids[:-1], 1),
        (ids[:, 1:], ids[:, :-1], 1),
        (ids[1:, 1:], ids[:-1, :-1], np.sqrt(2)),
        (ids[1:, :-1], ids[:-1, 1:], np.sqrt(2)),
    ]:
        good = (a >= 0) & (b >= 0)
        if d > 1:
            good &= mask[1:, 1:] & mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:]
        u, v = a[good], b[good]
        left.extend([u, v])
        right.extend([v, u])
        weight.extend([np.full(len(u), d)] * 2)
    return left, right, weight


def partition(mask, pose):
    """Return int32 ownership on a native H×W binary mask.

    Pose is a COCO-order array of shape (17,3), in x,y pixel coordinates,
    with visibility 0 (unavailable), 1 (inferred), or 2 (visible). Labels
    are -1 for background, 0 for head, torso and unsupported islands, and
    7/8, 9/10, 13/14, 15/16 for upper arms, forearms, thighs and shins.
    """
    mask = np.asarray(mask, dtype=bool)
    pose = np.asarray(pose, dtype=float)
    if mask.ndim != 2 or pose.shape != (17, 3):
        raise ValueError("expected an H x W mask and a 17 x 3 pose")
    out = np.where(mask, np.int32(0), np.int32(-1))
    known = (pose[:, 2] > 0) & np.isfinite(pose).all(axis=1)
    active = [j for j in LINKS if known[j] and known[j - 2]]
    if not mask.any() or not active:
        return out

    points = pose[:, :2]
    h, w = mask.shape
    scale = max(w, h)
    unit = max(1.0, scale / 100)
    y, x = np.nonzero(mask)
    xy = np.column_stack((x, y))
    ids = np.full(mask.shape, -1, dtype=np.int32)
    # Reserve 0..16 as one-way sources. A label cannot serve as a shortcut.
    ids[mask] = np.arange(len(x)) + 17
    left, right, weight = _graph(mask, ids)
    components, _ = ndimage.label(mask)
    dist, nearest = ndimage.distance_transform_edt(~mask, return_indices=True)

    # Keep only the cheapest incident source per vertex. A sparse matrix
    # would otherwise sum repeated seed edges at torso junctions.
    start = np.full(len(x) + 17, np.inf)
    label_at = np.zeros(len(start), np.int32)

    def attach(label, vertices, cost):
        better = vertices[start[vertices] > cost]
        start[better] = cost
        label_at[better] = label

    def snap(p):
        u, v = np.rint(np.clip(p, [0, 0], [w - 1, h - 1])).astype(int)
        if dist[v, u] > 2 * unit or np.hypot(*(p - [u, v])) > 2 * unit:
            return None
        return tuple(nearest[:, v, u])

    def line(label, p, q, cost):
        # A straight projected link may cross background. Ignore foreground
        # islands it happens to intersect unless a joint actually lands there.
        ends = [snap(p), snap(q)]
        allowed = [components[k] for k in ends if k is not None]
        if not allowed:
            return
        n = int(min(np.linalg.norm(p - q) * 2, scale * 4)) + 2
        u, v = np.rint(np.linspace(p, q, n)).astype(int).T
        valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        u, v = u[valid], v[valid]
        good = np.isin(components[v, u], allowed)
        vertices = [ids[k] for k in ends if k is not None]
        attach(label, np.unique(np.r_[ids[v[good], u[good]], vertices]), cost)

    def center(group):
        group = [i for i in group if known[i]]
        return points[group].mean(axis=0) if group else None

    neck = center([5, 6])
    hip = center([11, 12])
    face = center(range(5))
    for i, k in [(5, 6), (5, 11), (6, 12), (11, 12)]:
        if known[i] and known[k]:
            line(0, points[i], points[k], unit)
    if neck is not None and hip is not None:
        line(0, neck, hip, unit)
    for i in (5, 6, 11, 12):
        if known[i]:
            line(0, points[i], points[i], 0.1)

    # A conservative head core follows the face, even if a projected arm
    # intersects it. Restrict it to face components to spare nearby hands.
    core = np.zeros(len(x), dtype=bool)
    if face is not None:
        if neck is not None:
            line(0, face, neck, 0.1)
        facial = points[:5][known[:5]]
        spread = np.linalg.norm(facial - face, axis=1).max()
        radius = max(
            spread + 0.5 * unit,
            np.linalg.norm(face - neck) * 0.50 if neck is not None else 0,
        )
        radius = np.clip(radius, 2 * unit, 0.14 * scale)
        groups = [components[k] for p in facial if (k := snap(p)) is not None]
        core = np.isin(components[mask], groups) & (
            np.linalg.norm(xy - face, axis=1) <= radius
        )
        attach(0, ids[mask][core], 0.1)
        for p in facial:
            line(0, p, p, 0.1)

    for j in active:
        a, b = points[[j - 2, j]]
        length = np.linalg.norm(b - a)
        if length < 1:
            continue
        # Leave the pivot with its parent. The distal endpoint propagates
        # through hand/foot pixels along the silhouette.
        begin = a + (b - a) * min(0.25, unit / length)
        inferred = (pose[[j - 2, j], 2] < 2).sum()
        line(j, begin, b, 0.5 + inferred * 1.5 * unit)

    seeds = np.flatnonzero(np.isfinite(start))
    left.append(label_at[seeds])
    right.append(seeds)
    weight.append(start[seeds])
    size = len(x) + 17
    graph = csr_matrix(
        (np.concatenate(weight), (np.concatenate(left), np.concatenate(right))),
        shape=(size, size),
    )
    distance, _, source = dijkstra(
        graph,
        indices=[0, *LINKS],
        directed=True,
        min_only=True,
        return_predecessors=True,
    )
    owners = np.where(np.isfinite(distance[17:]), source[17:], 0)
    # With no root landmarks, limit extrapolation from isolated limb fragments.
    if neck is None and hip is None:
        owners[distance[17:] > 0.17 * scale] = 0
    owners[core] = 0
    out[mask] = owners
    return out
