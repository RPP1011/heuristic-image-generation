"""Select one persistent edit by projection footprint in the eight source views."""

import numpy as np

from . import anchor, sightline


def select(cloud, origin, radius, cams, path, direction):
    """Keep 16 nearest points and minimize projected spread for the other 48.

    A point splats most strongly near its source camera. Approximate that
    dependence at the anchor, with broad angular support for unseen views.
    Normalize per point so hiding a point is never itself a benefit.
    """
    center, count = anchor.unpack(path)
    normal = sightline.unpack(direction)
    cloud = np.asarray(cloud)
    origin = np.asarray(origin, float)
    if (
        count != 64
        or cloud.ndim != 2
        or cloud.shape[1] != 6
        or cloud.dtype != np.uint8
        or len(cloud) < count
        or len(cams) != 8
        or origin.shape != (3,)
        or not np.isfinite(origin).all()
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("expected 64 of at least 64 RGB5 codes and eight cameras")

    offsets = cloud[:, :3].astype(int) - center
    dist2 = np.sum(offsets**2, axis=1)
    near = np.argsort(dist2, kind="stable")[:384]
    unit = radius / 128
    position = origin + (center - 127.5) * unit
    delta = offsets[near] * unit
    locations = np.vstack([position, position + delta])
    rays = sightline.unit(np.stack([cam.center for cam in cams]) - position)
    provenance = cloud[near, 5] >> 5

    # Measure squared error in units of an eight-pixel disk. Penalize
    # invalid point depths, but skip views missing the anchor altogether.
    errors, weights, scales, valid = [], [], [], []
    for j, cam in enumerate(cams):
        xy, z = cam.project(locations)
        if z[0] <= 0 or not ((xy[0] >= 0) & (xy[0] < 128)).all():
            continue
        valid.append(j)
        scales.append(np.mean(np.square(cam.focal / (8 * z[0]))))
        error = np.sum(((xy[1:] - xy[0]) / 8) ** 2, axis=1)
        errors.append(np.where(z[1:] > 0, np.minimum(9, error), 9))
        chord = np.linalg.norm(rays[provenance] - rays[j], axis=1)
        facing = np.clip((rays[j] @ normal + 0.2) / 0.5, 0, 1)
        weights.append((0.1 + np.exp(-3 * chord)) * (0.15 + 0.85 * facing))

    if not valid:
        return near[:count], {"views": [], "overlap": count, "fallback": "nearest"}

    # A tether in 3D discourages long rays and edits through thin surfaces.
    projected = (np.array(errors) * weights).sum(0) / np.sum(weights, axis=0)
    tether = 0.1 * dist2[near] * unit**2 + 0.2 * (delta @ normal) ** 2
    cost = projected + np.median(scales) * tether
    core = 16
    tail = core + np.argsort(cost[core:], kind="stable")[: count - core]
    chosen = np.r_[np.arange(core), tail]
    return near[chosen], {
        "views": valid,
        "core": core,
        "overlap": int((chosen < count).sum()),
        "projected_mse_disks": float(projected[chosen].mean()),
        "nearest_mse_disks": float(projected[:count].mean()),
    }
