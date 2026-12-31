"""Calibrated MOVi-E inputs and evaluation-only truth for static surface clicks.

Only cameras, RGB, the grey arc and 2D source clicks go to the renderer.
Kubric segmentation, depth, rigid poses and flow define probes or diagnostics.
"""

import cv2
import numpy as np

from .geometry import rotations
from .view3d import SOURCE, TARGET, Camera

FRAMES = (0, *range(3, 24, 2))
MAX_DRIFT = 0.5


def _farthest(xy, labels, count=36):
    """One seed per instance before filling the remaining slots by distance."""
    if not len(xy):
        return np.empty(0, int)
    used = np.zeros(int(labels.max()) + 1, bool)
    dist = np.full(len(xy), np.inf)
    k = np.linalg.norm(xy - np.median(xy, axis=0), axis=1).argmin()
    result = []
    for _ in range(min(count, len(xy))):
        result.append(k)
        used[labels[k]] = True
        dist = np.minimum(dist, ((xy - xy[k]) ** 2).sum(axis=1))
        unseen = ~used[labels]
        k = np.where(unseen, dist, -1).argmax() if unseen.any() else dist.argmax()
    return np.array(result)


def _select(s, source, orient, count=36):
    seg = s["seg"][0]
    kernel = np.ones((3, 3), np.uint8)
    interior = cv2.erode(seg, kernel) == cv2.dilate(seg, kernel)
    interior[[0, -1]] = False
    interior[:, [0, -1]] = False
    y, x = np.nonzero((seg > 0) & ~s["dynamic"][seg])
    labels = seg[y, x].astype(int)
    xy = np.column_stack([x, y]).astype(float)
    rays = source.rays(xy)
    depth = s["depth"][0, y, x]
    points = source.center + rays * (depth / np.linalg.norm(rays, axis=1))[:, None]

    # A nominally static object may be knocked over. Bound the translation
    # plus rotation-induced displacement of every source-visible point at
    # every time, in units of one pixel at its nearest source radial range.
    drift = {}
    for ident in np.unique(labels):
        where = labels == ident
        centers = s["centers"][ident - 1]
        rot = orient[ident - 1]
        radius = np.linalg.norm(points[where] - centers[0], axis=1).max()
        delta = np.linalg.norm(centers - centers[0], axis=1)
        delta += radius * np.linalg.norm(rot - rot[0], ord=2, axis=(1, 2))
        drift[int(ident)] = float(delta.max() * s["focal"] / depth[where].min())
    static = [i for i, d in drift.items() if d <= MAX_DRIFT]
    good = np.flatnonzero(interior[y, x] & np.isin(labels, static))
    chosen = good[_farthest(xy[good], labels[good], count)]
    summary = {
        "source_drift_bound": {str(i): d for i, d in drift.items()},
        "drift_limit": MAX_DRIFT,
        "static_ids": static,
        "eligible_pixels": len(good),
        "click_ids": labels[chosen].tolist(),
    }
    return xy[chosen], labels[chosen], points[chosen], summary


def prepare(s, count=36):
    """Adapt scenes('test', i, diagnostic=True). A sparse clip can have <36 clicks."""
    f = s["focal"]
    cameras = [
        Camera(r * [-1, 1, -1], p, np.full(2, f), np.full(2, 63.5), 0.0)
        for r, p in zip(rotations(s["quat"]), s["pose"], strict=True)
    ]
    cams = [cameras[i] for i in FRAMES]
    rgb = s["rgb"][list(FRAMES)]
    arc_ids = np.arange(FRAMES[1] + 1)
    low = np.stack([cv2.cvtColor(s["rgb"][i], cv2.COLOR_RGB2GRAY) for i in arc_ids])
    high = np.stack(
        [cv2.resize(a, (512, 512), interpolation=cv2.INTER_LINEAR) for a in low]
    )
    arc = low, high, [cameras[i] for i in arc_ids], arc_ids

    orient = rotations(s["attitudes"].reshape(-1, 4)).reshape(-1, 24, 3, 3)
    clicks, labels, points, detail = _select(s, cams[0], orient, count)
    centers = s["centers"][labels - 1]
    rot = orient[labels - 1]
    local = np.einsum("ni,nij->nj", points - centers[:, 0], rot[:, 0])

    def world(t):
        return np.einsum("nj,nij->ni", local, rot[:, t]) + centers[:, t]

    # Same nearest-pixel visibility convention as motion.surface.project_tracks.
    targets = [FRAMES[i] for i in TARGET]
    positions, visible, in_frame, nearer, dynamic = [], [], [], [], []
    for t in targets:
        xyz = world(t)
        uv, z = cameras[t].project(xyz)
        valid = (z > 0) & ((uv >= 0) & (uv < 128)).all(axis=1)
        x, y = np.rint(uv).astype(int).clip(0, 127).T
        instance = s["seg"][t, y, x]
        distance = np.linalg.norm(xyz - cameras[t].center, axis=1)
        depth = s["depth"][t, y, x]
        same = instance == labels
        positions.append(uv)
        in_frame.append(valid)
        visible.append(valid & same & (abs(depth - distance) < 0.02 * distance))
        nearer.append(valid & (depth < 0.98 * distance))
        dynamic.append(nearer[-1] & s["dynamic"][instance])

    xy, seen, inside = map(np.stack, (positions, visible, in_frame))
    x, y = clicks.astype(int).T
    flow = cameras[1].project(world(1))[0] - clicks
    error = np.linalg.norm(flow - s["flow"][0, y, x], axis=1)
    detail.update(
        id=str(s["id"]),
        frames=list(FRAMES),
        source_frames=[FRAMES[i] for i in SOURCE],
        target_frames=targets,
        arc_frames=arc_ids.tolist(),
        flow_error_px=error.tolist(),
        seen=int(seen.sum()),
        inside=int(inside.sum()),
        nearer_mask=np.stack(nearer).tolist(),
        dynamic_mask=np.stack(dynamic).tolist(),
        nearer=int(np.sum(nearer)),
        dynamic_nearer=int(np.sum(dynamic)),
        uncertain=int(np.sum(inside & ~seen & ~np.stack(nearer))),
    )
    return cams, rgb, arc, clicks, xy, seen, inside, detail
