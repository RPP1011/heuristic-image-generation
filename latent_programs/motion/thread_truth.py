"""Evaluation-only MOVi-E clicks and rigid surface tracks for temporal edits.

Only the original image coordinates of the simulated clicks may pass to the
tracker. Instance masks, poses, depths and visibility stay on the scoring side.
"""

import cv2
import numpy as np

from .geometry import rotations
from .occlusion_movi import _farthest
from .support import lift

START = 3


def _clicks(scene, count):
    """Choose separated clicks from the original view, without future filtering."""
    if not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("expected a nonnegative click count")
    seg = scene["seg"][START]
    kernel = np.ones((3, 3), np.uint8)
    interior = cv2.erode(seg, kernel) == cv2.dilate(seg, kernel)
    interior[[0, -1]] = False
    interior[:, [0, -1]] = False
    y, x = np.nonzero(interior & (seg > 0))
    labels = seg[y, x].astype(int)
    xy = np.column_stack([x, y]).astype(float)
    moving = scene["dynamic"][labels]
    # Balance the two strata when possible. Use spare slots in either direction.
    take = min(int(moving.sum()), max(count // 2, count - int((~moving).sum())))
    indices = []
    for mask, size in ((moving, take), (~moving, count - take)):
        if size and mask.any():
            chosen = _farthest(xy[mask], labels[mask], size)
            indices.extend(np.flatnonzero(mask)[chosen])
    # Avoid communicating the motion stratum via the order of the input.
    order = np.sort(np.asarray(indices, int))
    return xy[order], labels[order]


def probes(scene, count=12):
    """Return n clicks at frame 3 and arrays indexed by (click, frame).

    The nearest pixel must match the original ID and radial distance within
    2% for a positive visibility label. A definite blocker requires a different
    foreground ID more than 2% nearer. Other misses remain ambiguous or outside.
    """
    clicks, labels = _clicks(scene, count)
    pos = scene["pose"]
    camera = rotations(scene["quat"])
    frames = len(pos)
    f = scene["focal"]
    x, y = clicks.astype(int).T
    depth = scene["depth"][START, y, x]
    points = lift(clicks, depth, f, pos[START], camera[START])
    centers = scene["centers"][labels - 1]
    if len(labels):
        attitudes = scene["attitudes"][labels - 1]
        rot = rotations(attitudes.reshape(-1, 4)).reshape(-1, frames, 3, 3)
        local = np.einsum("ni,nij->nj", points - centers[:, START], rot[:, START])
        world = centers + np.einsum("nj,ntij->nti", local, rot)
    else:
        world = np.empty((0, frames, 3))
    cam = np.einsum("nti,tij->ntj", world - pos, camera)
    z = -cam[..., 2]
    xy = 63.5 + cam[..., :2] * [f, -f] / np.maximum(z[..., None], 1e-8)
    inside = (z > 0) & ((xy >= 0) & (xy < 128)).all(-1)
    x, y = np.rint(xy).clip(0, 127).astype(int).transpose(2, 0, 1)
    t = np.arange(frames)
    instance = scene["seg"][t, y, x]
    observed = scene["depth"][t, y, x]
    distance = np.linalg.norm(cam, axis=-1)
    same = instance == labels[:, None]
    return {
        "clicks": clicks,
        "xy": xy,
        "visible": inside & same & (abs(observed - distance) < 0.02 * distance),
        "inside": inside,
        "labels": labels,
        "dynamic": scene["dynamic"][labels],
        "blocked": inside & ~same & (instance > 0) & (observed < 0.98 * distance),
    }
