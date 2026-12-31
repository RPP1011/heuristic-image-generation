"""Estimate 3D positions from short source-only arcs without adding scene codes."""

import itertools

import cv2
import numpy as np

from . import arc_track
from .program import colors


def follow(gray, xy, window):
    """Same valid prefixes as arc_track.trajectories. Stop processing lost points."""
    scale = gray.shape[1] / 128
    live = np.arange(len(xy))
    p = ((xy + 0.5) * scale - 0.5).astype("f").reshape(-1, 1, 2)
    history = [xy.astype(float)]
    options = {"winSize": (window, window), "maxLevel": 3, "minEigThreshold": 1e-4}
    for a, b in itertools.pairwise(gray):
        if not len(live):
            break
        end, s, e = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
        back, ss, _ = cv2.calcOpticalFlowPyrLK(b, a, end, None, **options)
        valid = (s.ravel() > 0) & (ss.ravel() > 0) & (e.ravel() < 22)
        valid &= np.linalg.norm(back - p, axis=-1).ravel() < 0.8
        loc = (end.reshape(-1, 2) + 0.5) / scale - 0.5
        valid &= ((loc >= 0) & (loc <= 127)).all(1)
        live = live[valid]
        p = end[valid]
        step = np.full(xy.shape, np.nan)
        step[live] = loc[valid]
        history.append(step)
    return np.stack(history)


def track(cloud, o, r, cams, rgb, arcs, *, stride=1, window=15):
    """Use adjacent frames within each of four source pairs, from both ends."""
    if len(cams) != 8 or len(arcs) != 4 or rgb.shape != (8, 128, 128, 3) or stride < 1:
        raise ValueError("expected four source intervals and eight views")
    xyz = o + (cloud[:, :3].astype("f") - 127.5) * (r / 128)
    result = np.zeros((len(cloud), 7))
    for k, c in enumerate(cams):
        gray, views, ids = arcs[k // 2]
        direction = -1 if k % 2 else 1
        idx = np.arange(len(gray))[::direction][::stride]
        if len(idx) < 4 or len(views) != len(ids) or len(ids) != len(gray):
            raise ValueError("need at least four calibrated frames")
        if not np.allclose(views[idx[0]].center, c.center):
            raise ValueError("wrong camera for interval")
        sel = np.flatnonzero((cloud[:, 5] >> 5) == k)
        if not len(sel):
            continue
        uv, _ = c.project(xyz[sel])
        pix = (2 * np.rint((uv - 1) / 2) + 1).clip(1, 127).astype(int)
        x, y = pix.T
        verified = (colors(cloud[sel]) == np.rint(rgb[k, y, x] * (31 / 255))).all(1)
        history = follow(gray[idx], pix, window)
        depth, q, residual, parallax, steps = arc_track.solve(
            history, [views[j] for j in idx], o, r
        )
        q[~verified] = 0
        result[sel] = np.column_stack((pix, depth, q, residual, parallax, steps))
    return result


def place(cloud, o, r, cams, observations, minimum=10):
    """Reposition, with a within-camera permutation negative control."""
    updated = cloud.copy()
    shuffled = cloud.copy()
    quality = np.zeros(len(cloud))
    trace = []
    rng = np.random.default_rng(317)
    for k, c in enumerate(cams):
        sel = np.flatnonzero(
            ((cloud[:, 5] >> 5) == k) & (observations[:, 3] >= minimum)
        )
        if not len(sel):
            trace.append({"source": k, "accepted": 0})
            continue
        xy = observations[sel, :2]
        rays = c.rays(xy)
        z = observations[sel, 2]
        for dest, depth in ((updated, z), (shuffled, rng.permutation(z))):
            xyz = c.center + rays * (r * depth[:, None])
            key = np.rint((xyz - o) * (128 / r) + 127.5)
            ok = ((key >= 0) & (key < 256)).all(1)
            dest[sel[ok], :3] = key[ok].astype(np.uint8)
            if dest is updated:
                quality[sel[ok]] = observations[sel[ok], 3]
        j = int(sel[np.argmax(quality[sel])])
        trace.append(
            {
                "source": k,
                "accepted": int((quality[sel] > 0).sum()),
                "example": {
                    "id": j,
                    "xy_depth_quality_residual_parallax_steps": observations[
                        j
                    ].tolist(),
                    "before": cloud[j, :3].tolist(),
                    "after": updated[j, :3].tolist(),
                },
            }
        )
    shifts = np.linalg.norm(updated[:, :3].astype(float) - cloud[:, :3], axis=1)
    return updated, shuffled, quality, shifts, trace
