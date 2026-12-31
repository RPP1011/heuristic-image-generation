"""Locate one source click from reciprocal texture matches in calibrated RGB."""

import numpy as np

from . import anchor
from .view3d import _sample

_AXIS = np.array([-4, -2, -1, 0, 1, 2, 4], dtype="f")
_PATCH = np.stack(np.meshgrid(_AXIS, _AXIS), axis=-1).reshape(-1, 2)
_WINDOW = np.exp(-np.sum(_PATCH**2, axis=1) / 12)
_OFFSETS = np.linspace(-0.40, 0.35, 151, dtype="f")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def costs(images, cams, i, j, click, depths):
    """Compare mean-adjusted patches on planes facing both cameras."""
    cam, other = cams[i], cams[j]
    patch = click + _PATCH
    rays = cam.rays(patch)
    axis = rays[len(rays) // 2]
    points = cam.center + axis * depths[:, None]
    normal = unit(points - other.center) + unit(axis)
    ratio = (normal @ axis)[:, None] / np.maximum(normal @ rays.T, 1e-6)
    samples = cam.center + rays[None] * (depths[:, None] * ratio)[:, :, None]
    uv, z = other.project(samples)
    valid = (z > 0) & ((uv >= 0) & (uv < 127)).all(-1)
    valid &= ((patch >= 0) & (patch < 127)).all(1)
    source = _sample(images[i], patch)[0]
    target = _sample(images[j], uv)
    # A truncated color residual limits unrelated background across boundaries.
    diff = target - source
    w = valid * _WINDOW
    norm = w.sum(1)
    w = w / np.maximum(1e-8, norm[:, None])
    shift = (w[:, :, None] * diff).sum(1)
    adjusted = np.minimum(np.abs(diff - shift[:, None]), 50).mean(-1)
    absolute = np.minimum(np.abs(diff), 70).mean(-1)
    cost = (w * (0.65 * adjusted + 0.35 * absolute)).sum(1)
    cost += 0.3 * absolute[:, len(rays) // 2]
    cost[(norm < 0.55 * _WINDOW.sum()) | ~valid[:, len(rays) // 2]] = 100
    return cost


def match(images, cams, origin, radius, click, j, depths, xyz):
    """Find an isolated cost minimum and require agreement back to camera 0."""
    other = cams[j]
    uv, z = other.project(xyz)
    angle = unit(xyz - cams[0].center) * unit(xyz - other.center)
    if (
        np.median(angle.sum(1)) < 0.12
        or not ((z > 0) & ((uv >= 0) & (uv < 127)).all(1)).any()
    ):
        return None
    cost = costs(images, cams, 0, j, click, depths)
    peak = int(cost.argmin())
    if cost[peak] >= 24:
        return None
    distances = np.linalg.norm(uv - uv[peak], axis=1)
    other_peak = (distances >= 3) & (cost < 100)
    if not other_peak.any():
        return None
    contrast = 1 - (cost[peak] + 3) / (cost[other_peak].min() + 3)
    if contrast < 0.10:
        return None
    # Sample the reverse ray on a lattice independent of the forward solution.
    reverse = (origin - other.center) @ other.rotation[:, 2] + radius * _OFFSETS
    reverse = reverse[reverse > 0.05 * radius]
    if not len(reverse):
        return None
    rev = costs(images, cams, j, 0, uv[peak], reverse)
    if rev.min() >= 24:
        return None
    back = other.center + other.rays(uv[peak]) * reverse[rev.argmin()]
    projected, positive = cams[0].project(back)
    cycle = float(np.linalg.norm(projected - click))
    if positive <= 0 or cycle > 2:
        return None
    parallax = float(np.sqrt(max(0, 1 - angle[peak].sum() ** 2)))
    strength = float(
        contrast
        * np.exp(-cost[peak] / 22)
        * min(1.0, parallax / 0.35)
        / (1 + cycle**2 / 4)
    )
    return {
        "view": j,
        "depth": float(depths[peak]),
        "xy": uv[peak].tolist(),
        "cycle_px": cycle,
        "cost": float(cost[peak]),
        "contrast": float(contrast),
        "weight": strength,
    }


def locate(cloud, origin, radius, cams, images, click):
    """Return a 3-byte point address and JSON trace. Use only eight source views."""
    frames = np.asarray(images)
    if len(cams) != 8 or frames.shape != (8, 128, 128, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected eight RGB byte images and source cameras")
    click = np.asarray(click, dtype="f")
    origin = np.asarray(origin)
    initial, stats = anchor.vote(cloud, origin, radius, cams[0], click)
    guide = stats["depth"]
    depths = stats["origin_depth"] + radius * _OFFSETS
    depths = depths[depths > 0.05 * radius]
    if not len(depths):
        raise ValueError("Origin behind source camera")
    axis = cams[0].rays(click)
    xyz = cams[0].center + axis * depths[:, None]
    frames = frames.astype("f")
    votes = []
    for j in range(1, len(cams)):
        row = match(frames, cams, origin, radius, click, j, depths, xyz)
        if row is not None:
            votes.append(row)
    trace = {"front_depth": guide, "votes": votes, "used": False, "depth": guide}
    if not votes:
        return initial, trace
    locations = np.array([r["depth"] for r in votes])
    weights = np.array([r["weight"] for r in votes])
    offsets = (locations - guide) / radius
    # Reward agreeing views and discount a distant isolated peak.
    agreement = np.exp(-0.5 * ((offsets[:, None] - offsets) / 0.025) ** 2)
    support = (agreement @ weights) / (1 + (offsets / 0.10) ** 2)
    best = int(support.argmax())
    trace["support"] = float(support[best])
    if support[best] < 0.08:
        return initial, trace
    local = agreement[best] * weights
    depth = float((local @ locations + 0.035 * guide) / (local.sum() + 0.035))
    trace.update(used=True, depth=depth)
    return anchor.center(cams[0].center + axis * depth, origin, radius), trace


def evaluate():
    """Read existing development data only. Reference clouds supply test questions."""
    from . import probes
    from . import view3d as v

    rows = []
    for split in ("real", "fresh", "unseen"):
        with np.load(v.ROOT / f"{split}.npz") as data:
            for i, seq in enumerate(data["ids"]):
                cams = [v.camera(data, i, j) for j in v.SOURCE]
                images = data["rgb"][i, list(v.SOURCE)]
                cached = v.ROOT / "anchor" / f"{seq}.npz"
                if cached.exists():
                    with np.load(cached) as source:
                        cloud = source["cloud"]
                        origin, radius = source["origin"], float(source["radius"])
                else:
                    clouds, origin, radius = v.reconstruct(images, cams)
                    cloud = clouds["stereo"]
                targets = [v.camera(data, i, j) for j in v.TARGET]
                queries = probes.clicks(probes.read(seq), cams[0], targets, radius)
                errors = []
                used = 0
                for click, truth, visible in queries:
                    front = anchor.vote(cloud, origin, radius, cams[0], click)[0]
                    candidate, trace = locate(
                        cloud, origin, radius, cams, images, click
                    )
                    used += trace["used"]
                    xyz = np.stack(
                        [
                            origin
                            + (anchor.unpack(path)[0].astype("f") - 127.5)
                            * (radius / 128)
                            for path in (front, candidate)
                        ]
                    )
                    for j, cam in enumerate(targets):
                        if visible[j]:
                            errors.append(
                                np.linalg.norm(cam.project(xyz)[0] - truth[j], axis=1)
                            )
                if not errors:
                    raise ValueError(f"No eligible probes on {seq}")
                mean = np.mean(errors, axis=0)
                rows.append(mean)
                print(split, seq, len(queries), used, len(errors), *mean, flush=True)
    values = np.array(rows, dtype=float)
    delta = values[:, 0] - values[:, 1]
    boot = np.random.default_rng(412).choice(delta, (10000, len(delta))).mean(1)
    print("Mean anchor pixels, front and texture", values.mean(0))
    print("Texture wins and ties", int((delta > 0).sum()), int((delta == 0).sum()))
    print(
        "Mean reduction and paired 95% interval",
        delta.mean(),
        np.quantile(boot, [0.025, 0.975]),
    )


if __name__ == "__main__":
    import cv2

    cv2.setNumThreads(1)
    evaluate()
