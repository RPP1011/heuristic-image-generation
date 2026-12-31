"""Measure parallax in the first source interval, before any evaluation view."""

import itertools
import sqlite3

import cv2
import numpy as np

from . import real
from . import view3d as v


def read(seq, first, last):
    """Read only timestamps between source images 00 and 01, endpoints included."""
    db = sqlite3.connect(f"file:{v.ROOT}/metadata.sqlite?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        rows = db.execute(
            """SELECT frame_number,frame_timestamp,_image_size,
              _viewpoint_R,_viewpoint_T,_viewpoint_focal_length,
              _viewpoint_principal_point,_viewpoint_colmap_distortion_coeffs,
              _viewpoint_intrinsics_format FROM frame_annots
              WHERE sequence_name=? AND frame_number BETWEEN ? AND ?
              ORDER BY frame_number""",
            (seq, int(first), int(last)),
        ).fetchall()
    finally:
        db.close()
    data = real._camera(rows)
    _, idx = np.unique(data["timestamps"], return_index=True)
    rgb, numbers, _ = real._decode(
        v.ROOT / (seq + ".mp4"), data["timestamps"][idx], data["source_hw"][idx]
    )
    batch = {k: a[None] for k, a in data.items()}
    cams = [v.camera(batch, 0, j) for j in idx]
    return rgb, cams, numbers


def follow(rgb, click):
    """Stop at the first unreliable step instead of jumping across an occlusion."""
    frames = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb]
    path = [np.asarray(click, dtype="f")]
    flow = {"winSize": (11, 11), "maxLevel": 2, "minEigThreshold": 1e-4}
    for a, b in itertools.pairwise(frames):
        start = path[-1].reshape(1, 1, 2)
        end, s, e = cv2.calcOpticalFlowPyrLK(a, b, start, None, **flow)
        if not s.item() or e.item() > 22 or (end < 1).any() or (end > 126).any():
            break
        back, s, _ = cv2.calcOpticalFlowPyrLK(b, a, end, None, **flow)
        if not s.item() or np.linalg.norm(start - back) > 0.75:
            break
        path.append(end.ravel())
    return np.stack(path)


def refine(path, cams, origin, radius, prior):
    """Keep a patch estimate unless motion separates nearby depths reliably."""
    base = (origin - cams[0].center) @ cams[0].rotation[:, 2]
    ray = cams[0].rays(path[0])
    depths = base + radius * np.linspace(-0.4, 0.4, 201)
    positions = cams[0].center + depths[:, None] * ray
    trace = {"length": len(path), "track": path.tolist(), "accepted": False}
    if len(path) < 4:
        trace["reason"] = "short"
        return prior, trace
    xy = np.stack([c.project(positions)[0] for c in cams[1 : len(path)]])
    err = np.linalg.norm(xy - path[1:, None], axis=-1)
    cost = np.minimum(err**2, 9).mean(0)
    k = int(cost.argmin())
    span = float(
        np.median(
            np.linalg.norm(xy[:, min(200, k + 10)] - xy[:, max(0, k - 10)], axis=-1)
        )
    )
    trace.update(depth=float(depths[k]), rms=float(np.sqrt(cost[k])), span=span)
    if span < 1.5 or cost[k] > 1.5**2 or k in (0, 200):
        trace["reason"] = "ambiguous"
        return prior, trace
    trace["accepted"] = True
    return positions[k], trace
