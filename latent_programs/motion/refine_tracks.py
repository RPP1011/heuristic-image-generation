"""Source-only triangulation of a stereo cloud by tracking in both time directions."""

import cv2
import numpy as np

from . import arc_track
from .program import colors


def refine(cloud, o, r, cams, images):
    """Replace only positions with reliable multi-frame evidence.

    The second cloud scrambles exactly the accepted replacement axial depths
    within each observing camera before applying the same lattice bounds.
    """
    if len(cams) != 8 or images.shape != (8, 128, 128, 3) or images.dtype != np.uint8:
        raise ValueError("Expected eight source cameras and RGB images")
    gray = np.stack([cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in images])
    xyz = o + (cloud[:, :3].astype("f") - 127.5) * (r / 128)
    fixed, control = cloud.copy(), cloud.copy()
    rng = np.random.default_rng(317)
    traces = []
    for k, cam in enumerate(cams):
        indices = np.flatnonzero((cloud[:, 5] >> 5) == k)
        if not len(indices):
            continue
        uv, _ = cam.project(xyz[indices])
        xy = (2 * np.rint((uv - 1) / 2) + 1).clip(1, 127).astype(int)
        x, y = xy.T
        verified = (
            colors(cloud[indices]) == np.rint(images[k, y, x] * (31 / 255))
        ).all(1)
        best = np.zeros(len(xy))
        depth = np.zeros(len(xy))
        steps = np.zeros(len(xy), int)
        for step in (1, -1):
            ids = list(range(k, 8 if step == 1 else -1, step))[:6]
            if len(ids) < 4:
                continue
            history = arc_track.trajectories(gray[ids], xy.astype("f"), 11)
            if len(history) < 4:
                continue
            z, q, _, _, n = arc_track.solve(history, [cams[j] for j in ids], o, r)
            use = q > best
            depth[use] = z[use]
            best[use] = q[use]
            steps[use] = step * n[use]
        ok = verified & (best >= 10)
        candidates = indices[ok]
        rays = cam.rays(xy[ok])
        z = depth[ok]
        example = None
        changes = []
        for output, d in ((fixed, z), (control, rng.permutation(z))):
            new = cam.center + rays * (r * d[:, None])
            key = np.rint((new - o) * (128 / r) + 127.5)
            valid = ((key >= 0) & (key < 256)).all(1)
            output[candidates[valid], :3] = key[valid].astype(np.uint8)
            changes.append(
                int(
                    np.sum(
                        np.any(output[candidates, :3] != cloud[candidates, :3], axis=1)
                    )
                )
            )
        if len(candidates):
            i = int(np.flatnonzero(ok)[0])
            j = int(indices[i])
            example = {
                "index": j,
                "pixel": xy[i].tolist(),
                "steps": int(steps[i]),
                "quality": float(best[i]),
                "depth": float(depth[i]),
                "before": cloud[j, :3].tolist(),
                "after": fixed[j, :3].tolist(),
            }
        traces.append(
            {
                "source": k,
                "verified": int(verified.sum()),
                "accepted": len(candidates),
                "changed": changes,
                "example": example,
            }
        )
    return fixed, control, traces
