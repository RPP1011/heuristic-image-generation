"""Compare the material between a persistent edit and two cameras."""

import numpy as np

from . import anchor, interval_select, locked, sightline

# Rounded development cutoffs. 'previous' keeps its historical operating point.
CUT = {
    "previous": 0.04,
    "radius": 0.57,
    "absolute": -2.30,
    "relative": -0.25,
    "combined": 0.32,
}


def material(xyz, key, camera):
    """Integrated point count in a soft tube, with inputs in lattice units."""
    ray = camera - key
    length = np.linalg.norm(ray)
    if length <= 1e-8 or not np.isfinite(length):
        raise ValueError("camera must be distinct from the edit")
    offset = xyz - key
    axial = offset @ (ray / length)
    valid = (axial > 1.9) & (axial < length)
    if not np.any(valid):
        return 0.0
    perp = offset[valid] - axial[valid, None] * (ray / length)
    d2 = np.einsum("ij,ij->i", perp, perp)
    mass = np.exp(-d2 / 32) * np.minimum(1, (axial[valid] - 1.9) / 3)
    return float(mass.sum())


def decide(cloud, o, r, src, target, path, direction):
    """Use the first source as the known view of the original click."""
    if len(src) != 8 or not np.isfinite(r) or r <= 0:
        raise ValueError("expected eight cameras and positive radius")
    key, count = anchor.unpack(path)
    if count != 64:
        raise ValueError("expected a 64-point command")
    _, info = sightline.decision(cloud, o, r, src, target, path, direction)
    xyz = cloud[:, :3].astype(float)
    start, end = [
        material(xyz, key, (cam.center - o) * (128 / r) + 127.5)
        for cam in (src[0], target)
    ]
    radius = float(np.linalg.norm(key - 127.5) / 128)
    delta = float(np.log1p(start) - np.log1p(end))
    old = info["score"]
    return {
        "scores": {
            "previous": old,
            "radius": old + 2 * radius,
            "absolute": float(old + 2 * radius - 0.6 * np.log1p(end)),
            "relative": old + 0.6 * delta,
            "combined": old + 2 * radius + 0.6 * delta,
        },
        "cosine": info["cosine"],
        "clear": info["clear"],
        "distance": radius,
        "source_mass": start,
        "query_mass": end,
        "log_ratio": delta,
    }


def select(cloud, o, r, src, command):
    return interval_select.select(
        cloud, o, r, src, command["path"], command["direction"]
    )[0]


def draw(cloud, o, r, src, target, command, *, rule="combined", tint=(20, -18, 6)):
    """One fixed edit. Independent of prior views, target RGB and reference labels."""
    ids = select(cloud, o, r, src, command)
    trace = decide(cloud, o, r, src, target, command["path"], command["direction"])
    show = trace["scores"][rule] >= CUT[rule]
    base, (edit,) = locked.draw(cloud, o, r, src, target, [ids if show else []], tint)
    trace.update(show=show, ids=ids.tolist(), rule=rule, cutoff=CUT[rule])
    return base, edit, trace
